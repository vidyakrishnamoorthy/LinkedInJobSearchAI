from __future__ import annotations

import io
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple, Union

import pandas as pd
import streamlit as st
from rapidfuzz import fuzz

try:
    from ai_client import model_client
except Exception as exc:  # pragma: no cover - graceful degradation
    model_client = None  # type: ignore
    MODEL_CLIENT_ERROR = str(exc)
else:
    MODEL_CLIENT_ERROR = ""

try:
    from docx import Document
except ImportError:  # pragma: no cover - optional dependency
    Document = None  # type: ignore

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - optional dependency
    PdfReader = None  # type: ignore


BASE_DIR = Path(__file__).parent
JOB_DATA_PATH = BASE_DIR / "data" / "sample_jobs.json"

DEGREE_RANK = {
    "associate": 1,
    "bachelor": 2,
    "ba": 2,
    "bs": 2,
    "master": 3,
    "mba": 3,
    "msc": 3,
    "ms": 3,
    "master of science": 3,
    "ma": 3,
    "doctor": 4,
    "phd": 4,
}

DEGREE_DISPLAY = {
    "ba": "BA",
    "bs": "BS",
    "ms": "MS",
    "msc": "MSc",
    "mba": "MBA",
    "phd": "PhD",
}

SECTION_KEYWORDS = {
    "experience",
    "professional experience",
    "work experience",
    "summary",
    "education",
    "certifications",
    "licenses",
    "publications",
    "research",
    "papers",
    "projects",
    "personal projects",
    "skills",
}

PUBLICATION_HINTS = [
    "conference",
    "journal",
    "proceedings",
    "publication",
    "arxiv",
    "symposium",
    "workshop",
    "cited",
    "transaction",
    "press",
]

MONTH_TOKENS = [
    "jan",
    "feb",
    "mar",
    "apr",
    "may",
    "jun",
    "jul",
    "aug",
    "sep",
    "sept",
    "oct",
    "nov",
    "dec",
]

SAMPLE_RESUME = """
Alex Taylor
Senior Data Scientist | Product Analytics
San Francisco, CA • alex.taylor@email.com • 555-555-1212

SUMMARY
Product-focused data scientist with 8 years driving experimentation, machine learning, and storytelling for growth-stage SaaS.

EXPERIENCE
Senior Data Scientist, Growth Experimentation — Figma — 2021-Present
• Built uplift models in Python and SQL that drove +12% activation.
• Partnered with PMs to prioritize roadmap using causal impact analysis.
Data Scientist — Atlassian — 2018-2021
• Led company-wide experiment design council.

EDUCATION
M.S. Statistics, University of Washington
""".strip()


AI_WARNING_KEY = "ai_improvement_warning_shown"

if hasattr(st, "cache_data"):
    cache_decorator = st.cache_data
    cache_kwargs = {"show_spinner": False}
else:
    cache_decorator = st.cache
    cache_kwargs = {}


@cache_decorator(**cache_kwargs)
def load_job_data() -> List[Dict]:
    with JOB_DATA_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def toggle(label: str, value: bool = False, **kwargs) -> bool:
    if hasattr(st, "toggle"):
        return st.toggle(label, value=value, **kwargs)
    return st.checkbox(label, value=value, **kwargs)


def _warn_ai_once(message: str) -> None:
    if st.session_state.get(AI_WARNING_KEY):
        return
    st.warning(f"AI-generated improvement tips fell back to heuristics: {message}")
    st.session_state[AI_WARNING_KEY] = True


def build_fallback_improvements(
    missing_skills: List[str],
    job: Dict,
    degree_label: str,
) -> List[str]:
    improvements: List[str] = [
        f"Highlight measurable wins that showcase {skill} proficiency."
        for skill in missing_skills[:3]
    ]
    if len(improvements) < 3 and degree_label.lower() == "not specified":
        improvements.append(
            f"Call out education or certifications that satisfy the {job['min_education']} expectation."
        )
    general_pool = [
        "Quantify business impact for the most recent projects to signal scale.",
        "Emphasize cross-functional partnerships that mirror the role's stakeholders.",
        "Add forward-looking initiatives that show thought leadership for the role.",
    ]
    for tip in general_pool:
        if len(improvements) >= 3:
            break
        improvements.append(tip)
    return improvements[:3]


def format_skill_label(skill: str) -> str:
    if len(skill) <= 3:
        return skill.upper()
    return skill.title()


def extract_resume_skill_stats(text: str, job_skills: List[str]) -> List[Tuple[str, int]]:
    lowered = text.lower()
    stats: List[Tuple[str, int]] = []
    seen: set[str] = set()
    for skill in job_skills:
        keyword = skill.lower()
        if keyword in seen:
            continue
        seen.add(keyword)
        pattern = rf"\b{re.escape(keyword)}\b"
        matches = re.findall(pattern, lowered)
        count = len(matches)
        if count:
            stats.append((keyword, count))
    stats.sort(key=lambda item: (-item[1], item[0]))
    return stats


def compute_industry_top_skills(
    jobs: List[Dict],
    last_role: str,
    limit: int = 5,
) -> List[Tuple[str, int]]:
    role_lower = last_role.lower()
    relevant_jobs = [
        job
        for job in jobs
        if any(target in role_lower for target in job.get("last_role_targets", []))
    ]
    if not relevant_jobs:
        relevant_jobs = jobs
    freq: Counter[str] = Counter()
    for job in relevant_jobs:
        freq.update(skill.lower() for skill in job.get("skills", []))
    return freq.most_common(limit)


def compute_role_alignment_score(job_title: str, resume_roles: List[str]) -> float:
    if not resume_roles:
        return 50.0
    sum_weight = 0.0
    weighted_score = 0.0
    decay = 0.82
    weight = 1.0
    target_title = job_title.lower()
    for role in resume_roles:
        similarity = fuzz.partial_ratio(role.lower(), target_title)
        weighted_score += weight * similarity
        sum_weight += weight
        weight *= decay
    if sum_weight == 0:
        return 50.0
    return weighted_score / sum_weight


def hide_index(df: pd.DataFrame):
    try:
        return df.style.hide(axis="index")  # pandas >=1.4
    except Exception:
        try:
            return df.style.hide_index()  # older pandas fallback
        except Exception:
            return df


def build_resume_strength_fallbacks(
    resume_skill_stats: List[Tuple[str, int]],
    resume_roles: List[str],
    certifications: List[str],
    projects: List[str],
    publications: List[str],
) -> Tuple[List[str], List[str]]:
    strengths: List[str] = []
    for role in resume_roles[:3]:
        strengths.append(f"Recent experience as {role} signals hands-on leadership.")
    for skill, _ in resume_skill_stats:
        if len(strengths) >= 5:
            break
        strengths.append(f"Demonstrated proficiency in {format_skill_label(skill)} across projects.")
    for cert in certifications:
        if len(strengths) >= 5:
            break
        strengths.append(f"Credentialed in {cert} to validate expertise.")
    for project in projects:
        if len(strengths) >= 5:
            break
        strengths.append(f"Delivered project: {project}.")
    for publication in publications:
        if len(strengths) >= 5:
            break
        strengths.append(f"Published work: {publication}.")
    filler_strengths = [
        "Shows adaptable experience across multiple roles.",
        "Communicates impact-oriented achievements.",
        "Demonstrates ownership of measurable outcomes.",
        "Balances technical depth with stakeholder alignment.",
    ]
    while len(strengths) < 5 and filler_strengths:
        strengths.append(filler_strengths.pop(0))
    improvements = [
        "Quantify scope, budgets, and business impact for signature projects.",
        "Highlight cross-functional wins with data to show influence.",
        "Call out modern tooling or certifications aligned with target roles.",
        "Add forward-looking initiatives that demonstrate strategic ownership.",
        "Include mentoring or leadership examples to underline people impact.",
    ]
    return strengths[:5], improvements[:5]


def parse_strengths_response(raw_text: str) -> Tuple[List[str], List[str]]:
    strengths: List[str] = []
    improvements: List[str] = []
    current = "strengths"
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        lower = stripped.lower()
        if lower.startswith("strength"):
            current = "strengths"
            continue
        if lower.startswith("improvement") or lower.startswith("opportun"):
            current = "improvements"
            continue
        cleaned = stripped.lstrip("-•0123456789. ").strip()
        if not cleaned:
            continue
        if current == "strengths":
            strengths.append(cleaned)
        else:
            improvements.append(cleaned)
    return strengths[:5], improvements[:5]


def generate_resume_highlights(
    resume_text: str,
    resume_skill_stats: List[Tuple[str, int]],
    resume_roles: List[str],
    certifications: List[str],
    projects: List[str],
    publications: List[str],
) -> Tuple[List[str], List[str]]:
    fallback = build_resume_strength_fallbacks(
        resume_skill_stats,
        resume_roles,
        certifications,
        projects,
        publications,
    )
    if model_client is None:
        if MODEL_CLIENT_ERROR:
            _warn_ai_once(MODEL_CLIENT_ERROR)
        return fallback

    prompt = f"""
You are reviewing a candidate resume. List exactly two sections:
Strengths:
1. ...
5. ...
Improvements:
1. ...
5. ...
Each bullet must be a single-sentence, action-oriented insight. Focus on resume evidence—not generic praise.

Certifications: {', '.join(certifications) if certifications else 'Not explicitly listed'}
Projects: {', '.join(projects) if projects else 'Not explicitly listed'}
Publications: {', '.join(publications) if publications else 'Not explicitly listed'}

Resume:
{resume_text[:2000]}
""".strip()

    try:
        raw_response = model_client(prompt)
    except Exception as exc:  # pragma: no cover
        _warn_ai_once(str(exc))
        return fallback

    strengths, improvements = parse_strengths_response(raw_response)
    final_strengths = strengths if strengths else fallback[0]
    final_improvements = improvements if improvements else fallback[1]
    return final_strengths[:5], final_improvements[:5]


def parse_ai_list(raw_text: str, limit: int = 3) -> List[str]:
    suggestions: List[str] = []
    for line in raw_text.splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        cleaned = cleaned.lstrip("-•0123456789. ").strip()
        if cleaned:
            suggestions.append(cleaned)
        if len(suggestions) == limit:
            break
    if not suggestions and raw_text:
        parts = [part.strip() for part in raw_text.split(";") if part.strip()]
        suggestions.extend(parts[:limit])
    return suggestions[:limit]


def generate_improvements(
    resume_text: str,
    job: Dict,
    missing_skills: List[str],
    degree_label: str,
) -> List[str]:
    fallback = build_fallback_improvements(missing_skills, job, degree_label)
    if model_client is None:
        if MODEL_CLIENT_ERROR:
            _warn_ai_once(MODEL_CLIENT_ERROR)
        return fallback

    prompt = f"""
You are a concise career coach. Given a candidate resume and a job, list three actionable recommendations to make the candidate more competitive. Each item must be a single sentence.

Resume snippet:
{resume_text[:2000]}

Target job: {job['title']} at {job['company']}
Key skills expected: {', '.join(job['skills'])}
Skills not clearly present in the resume: {', '.join(missing_skills) if missing_skills else 'none explicitly missing'}
Minimum education: {job['min_education']} (candidate claims: {degree_label})
Respond with 3 numbered tips focused on resume, skill, or education improvements.
""".strip()

    try:
        raw_response = model_client(prompt)
    except Exception as exc:  # pragma: no cover - runtime API error
        _warn_ai_once(str(exc))
        return fallback

    ai_suggestions = parse_ai_list(raw_response, limit=3)
    return ai_suggestions if ai_suggestions else fallback


def _looks_like_job_header(line: str) -> bool:
    normalized = line.lower()
    if " | " in line and any(char.isdigit() for char in line):
        return True
    if any(month in normalized for month in MONTH_TOKENS) and (
        " - " in line or "–" in line or "—" in line
    ):
        return True
    return False


def _is_upper_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    words = stripped.replace("/", " ").split()
    letters = [char for char in stripped if char.isalpha()]
    if not letters:
        return False
    if stripped.isupper() and len(words) <= 12:
        return True
    upper_ratio = sum(char.isupper() for char in letters) / len(letters)
    return upper_ratio >= 0.85 and len(words) <= 6


def extract_sections(text: str, header_keywords: Iterable[str] | str) -> List[str]:
    lines = text.splitlines()
    sections: List[str] = []
    bucket: List[str] = []
    keywords = (
        {header_keywords.lower()}
        if isinstance(header_keywords, str)
        else {keyword.lower() for keyword in header_keywords}
    )

    def matches_targets(line_lower: str) -> bool:
        return any(keyword in line_lower for keyword in keywords)

    capturing = False
    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        lower = stripped.lower()
        target_hit = matches_targets(lower)
        if target_hit:
            if capturing and bucket:
                sections.append("\n".join(bucket).strip())
                bucket = []
            capturing = True
            continue
        if not capturing:
            continue
        if _is_upper_heading(stripped) and not matches_targets(lower):
            if bucket:
                sections.append("\n".join(bucket).strip())
                bucket = []
            capturing = False
            continue
        if _looks_like_job_header(stripped):
            if bucket:
                sections.append("\n".join(bucket).strip())
                bucket = []
            capturing = False
            continue
        bucket.append(stripped)

    if capturing and bucket:
        sections.append("\n".join(bucket).strip())

    return sections


def extract_section(text: str, header_keywords: Iterable[str] | str) -> str:
    sections = extract_sections(text, header_keywords)
    return sections[0] if sections else ""


def extract_education_section(text: str) -> str:
    return extract_section(text, "education")


def extract_section_items(
    section_text: Union[str, Sequence[str]], max_items: int = 5
) -> List[str]:
    items: List[str] = []
    if isinstance(section_text, str):
        sources = [section_text]
    else:
        sources = list(section_text)
    if not any(sources):
        return items
    for source in sources:
        for raw_line in (source or "").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            cleaned = stripped.lstrip("-•–—*0123456789. ").strip()
            if not cleaned:
                continue
            if cleaned not in items:
                items.append(cleaned)
            if len(items) >= max_items:
                return items
    return items


def extract_certifications(text: str, max_items: int = 5) -> List[str]:
    sections = extract_sections(text, ["certifications", "licenses", "credentials"])
    return extract_section_items(sections, max_items)


def extract_projects(text: str, max_items: int = 5) -> List[str]:
    sections = extract_sections(
        text,
        ["projects", "selected projects", "notable projects", "personal projects"],
    )
    filtered_sections = []
    for section in sections:
        lines = [line.strip() for line in section.splitlines() if line.strip()]
        if any("project" in line.lower() or " – " in line or " - " in line for line in lines):
            filtered_sections.append(section)
    if filtered_sections:
        sections = filtered_sections

    def consolidated(lines: List[str]) -> List[str]:
        combined: List[str] = []
        separators = [" - ", " – ", " — "]
        for line in lines:
            normalized = line.rstrip("-").strip()
            if not normalized:
                continue
            looks_like_title = any(
                sep in normalized for sep in separators
            ) or normalized.lower().startswith(("project", "personal project"))
            if looks_like_title:
                combined.append(normalized)
            elif combined:
                combined[-1] = f"{combined[-1]} {normalized}".strip()
        return combined

    items = consolidated(extract_section_items(sections, max_items * 4))
    if not items:
        experience = extract_section(text, "experience") or text
        for line in experience.splitlines():
            if "project" in line.lower():
                cleaned = line.strip().lstrip("-•–—* ").strip()
                if cleaned and cleaned not in items:
                    items.append(cleaned)
                if len(items) >= max_items:
                    break
    return items[:max_items]


def extract_publications(text: str, max_items: int = 5) -> List[str]:
    sections = extract_sections(text, ["publications", "research", "papers"])
    items = extract_section_items(sections, max_items * 2)
    prioritized = [
        item
        for item in items
        if any(hint in item.lower() for hint in PUBLICATION_HINTS)
    ]
    source = prioritized if prioritized else items
    return source[:max_items]


def build_portfolio_keywords(
    certifications: List[str],
    projects: List[str],
    publications: List[str],
) -> Set[str]:
    tokens: Set[str] = set()
    for entry in certifications + projects + publications:
        lower = entry.lower()
        for token in re.split(r"[^a-z0-9+]+", lower):
            cleaned = token.strip()
            if len(cleaned) < 3:
                continue
            tokens.add(cleaned)
    return tokens


def _format_degree_label(raw_label: str) -> str:
    return DEGREE_DISPLAY.get(raw_label, raw_label.title())


def _detect_degree_in_text(text: str) -> Tuple[str, int]:
    lowered = text.lower()
    normalized = re.sub(r"[^\w\s]", "", lowered)
    best_match = ("Not specified", 0)
    for label, rank in DEGREE_RANK.items():
        if label in lowered or label in normalized:
            if rank > best_match[1]:
                best_match = (label, rank)
    label_key, rank = best_match
    if rank == 0:
        return best_match
    return (_format_degree_label(label_key), rank)


def read_resume(uploaded_file: st.runtime.uploaded_file_manager.UploadedFile | None) -> str:
    if not uploaded_file:
        return ""

    suffix = Path(uploaded_file.name).suffix.lower()
    buffer = uploaded_file.read()
    uploaded_file.seek(0)

    if suffix == ".pdf":
        if PdfReader is None:
            st.warning("Install pypdf to read PDF resumes.")
            return ""
        reader = PdfReader(io.BytesIO(buffer))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)

    if suffix == ".docx":
        if Document is None:
            st.warning("Install python-docx to read DOCX resumes.")
            return ""
        document = Document(io.BytesIO(buffer))
        return "\n".join(paragraph.text for paragraph in document.paragraphs)

    try:
        return buffer.decode("utf-8")
    except UnicodeDecodeError:
        return buffer.decode("latin-1", errors="ignore")


def extract_last_role(text: str) -> str:
    roles = extract_resume_roles(text)
    if roles:
        return roles[0]
    return "Experienced professional"


def extract_resume_roles(text: str, max_roles: int = 6) -> List[str]:
    role_keywords = [
        "engineer",
        "scientist",
        "analyst",
        "manager",
        "architect",
        "consultant",
        "recruiter",
        "designer",
        "specialist",
        "lead",
        "director",
    ]
    experience_text = extract_section(text, "experience")
    source_lines = experience_text.splitlines() if experience_text else text.splitlines()
    candidates: List[str] = []
    seen: set[str] = set()
    for raw_line in source_lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        lower = stripped.lower()
        if any(keyword in lower for keyword in role_keywords):
            if stripped not in seen:
                candidates.append(stripped)
                seen.add(stripped)
        if len(candidates) >= max_roles:
            break
    if not candidates:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        for line in lines[:60]:
            lower = line.lower()
            if any(keyword in lower for keyword in role_keywords):
                candidates.append(line)
                break
    return candidates


def extract_highest_degree(text: str) -> Tuple[str, int]:
    education_text = extract_education_section(text)
    if education_text.strip():
        detected = _detect_degree_in_text(education_text)
        if detected[1] > 0:
            return detected
    return _detect_degree_in_text(text)


def score_job(
    job: Dict,
    resume_text: str,
    resume_roles: List[str],
    resume_skills: List[str],
    resume_degree_rank: int,
    degree_label: str,
    portfolio_keywords: Set[str],
) -> Dict:
    title_score = compute_role_alignment_score(job["title"], resume_roles)
    skill_overlap = len(set(resume_skills) & set(map(str.lower, job["skills"]))) / max(len(job["skills"]), 1)
    required_rank = DEGREE_RANK.get(job["min_education"].split()[0].lower(), 1)
    education_score = 1 if resume_degree_rank >= required_rank else 0
    job_tokens: Set[str] = set()
    for source in job.get("skills", []):
        job_tokens.update(re.split(r"[^a-z0-9+]+", source.lower()))
    for highlight in job.get("highlights", []):
        job_tokens.update(re.split(r"[^a-z0-9+]+", highlight.lower()))
    job_tokens = {token for token in job_tokens if len(token) >= 3}
    portfolio_overlap = (
        len(job_tokens & portfolio_keywords) / max(len(job_tokens), 1) if job_tokens else 0
    )
    final_score = (
        0.45 * (title_score / 100)
        + 0.3 * skill_overlap
        + 0.15 * education_score
        + 0.1 * portfolio_overlap
    )

    resume_skill_set = set(resume_skills)
    missing_skills = [
        skill for skill in job["skills"] if skill.lower() not in resume_skill_set
    ]
    improvements = generate_improvements(resume_text, job, missing_skills, degree_label)

    return {
        "Job Title": job["title"],
        "Company": job["company"],
        "Location": job["location"],
        "Confidence %": round(final_score * 100, 1),
        "Company Likability (employee rating)": job["company_likability"],
        "LinkedIn URL": job["linkedin_url"],
        "Salary Range": job["salary_range"],
        "Highlights": job["highlights"],
        "Improvements": improvements,
    }


def main() -> None:
    st.set_page_config(page_title="LinkedIn Role Matching", layout="wide")
    st.title("Resume-aware LinkedIn Role Finder")
    st.caption("Upload a resume to surface LinkedIn-style opportunities matched on role history and education.")

    with st.sidebar:
        st.header("1. Upload resume")
        uploaded_resume = st.file_uploader("PDF, DOCX, or TXT", type=["pdf", "docx", "txt"])
        use_sample = toggle("Use sample resume", value=not uploaded_resume)
        st.header("2. Add context (optional)")
        additional_context = st.text_area(
            "Add role preferences, industries, or goals to enrich the profile.", height=120
        )

    resume_text = ""
    if uploaded_resume:
        resume_text = read_resume(uploaded_resume)
    elif use_sample:
        resume_text = SAMPLE_RESUME

    if additional_context:
        resume_text = f"{resume_text}\n{additional_context}"

    if not resume_text.strip():
        st.info("Upload a resume or enable the sample resume to get started.")
        return

    jobs = load_job_data()
    all_skills = sorted({skill.lower() for job in jobs for skill in job["skills"]})

    resume_roles = extract_resume_roles(resume_text)
    last_role = resume_roles[0] if resume_roles else "Experienced professional"
    degree_label, degree_rank = extract_highest_degree(resume_text)
    resume_skill_stats = extract_resume_skill_stats(resume_text, all_skills)
    resume_skills = [skill for skill, _ in resume_skill_stats]
    industry_skill_stats = compute_industry_top_skills(jobs, last_role)
    certifications = extract_certifications(resume_text)
    projects = extract_projects(resume_text)
    publications = extract_publications(resume_text)
    portfolio_keywords = build_portfolio_keywords(certifications, projects, publications)
    resume_strengths, resume_gaps = generate_resume_highlights(
        resume_text,
        resume_skill_stats,
        resume_roles,
        certifications,
        projects,
        publications,
    )

    st.subheader("Resume summary")
    st.write(f"**Last detected role:** {last_role}")
    st.write(f"**Highest education:** {degree_label}")
    skill_summary = ", ".join(format_skill_label(skill) for skill in resume_skills)
    st.write(
        f"**Skills detected:** {skill_summary if resume_skills else 'No direct overlaps; consider adding explicit skills.'}"
    )
    if resume_roles:
        st.write(
            "**Role history (newest → oldest):** "
            + " → ".join(resume_roles)
        )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Industry focus skills (top 5):**")
        if industry_skill_stats:
            for idx, (skill, count) in enumerate(industry_skill_stats, start=1):
                st.write(f"{idx}. {format_skill_label(skill)} ({count} mentions across similar roles)")
        else:
            st.write("No benchmark roles matched yet.")
    with col2:
        st.markdown("**Top skills we found in your resume:**")
        top_resume_skills = resume_skill_stats[:5]
        if top_resume_skills:
            for idx, (skill, count) in enumerate(top_resume_skills, start=1):
                st.write(f"{idx}. {format_skill_label(skill)} (seen {count}x)")
        else:
            st.write("Add explicit skill keywords to highlight your experience.")

    st.markdown("### Credentials, projects, and publications")
    st.markdown("**Certifications & licenses:**")
    if certifications:
        for idx, cert in enumerate(certifications[:5], start=1):
            st.write(f"{idx}. {cert}")
    else:
        st.write("List certifications or credentials to boost credibility.")

    st.markdown("**Projects / Personal projects:**")
    if projects:
        for idx, proj in enumerate(projects[:5], start=1):
            st.write(f"{idx}. {proj}")
    else:
        st.write("Add a 'Projects' or 'Personal Projects' section with measurable outcomes.")

    st.markdown("**Publications / Research:**")
    if publications:
        for idx, pub in enumerate(publications[:5], start=1):
            st.write(f"{idx}. {pub}")
    else:
        st.write("Share publications, talks, or research to stand out.")

    st.markdown("### Resume insights")
    insight_col1, insight_col2 = st.columns(2)
    with insight_col1:
        st.markdown("**Strengths we spotted (top 5):**")
        for idx, item in enumerate(resume_strengths, start=1):
            st.write(f"{idx}. {item}")
    with insight_col2:
        st.markdown("**Improvement opportunities (top 5):**")
        for idx, item in enumerate(resume_gaps, start=1):
            st.write(f"{idx}. {item}")

    scored_jobs = [
        score_job(
            job,
            resume_text,
            resume_roles,
            resume_skills,
            degree_rank,
            degree_label,
            portfolio_keywords,
        )
        for job in jobs
    ]
    scored_jobs.sort(key=lambda item: item["Confidence %"], reverse=True)

    st.subheader("Matched roles")
    top_df = pd.DataFrame(
        [
            {
                "Job Title": entry["Job Title"],
                "Company": entry["Company"],
                "Confidence %": entry["Confidence %"],
                "Company Likability": entry["Company Likability (employee rating)"],
            }
            for entry in scored_jobs
        ]
    ).reset_index(drop=True)
    st.dataframe(hide_index(top_df))

    for entry in scored_jobs:
        with st.expander(
            f"{entry['Job Title']} at {entry['Company']} — {entry['Confidence %']}% match"
        ):
            st.write(f"**Location:** {entry['Location']}")
            st.write(f"**Company likability:** {entry['Company Likability (employee rating)']}")
            st.write(f"**Salary range:** {entry['Salary Range']}")
            st.write("**Role highlights:**")
            for highlight in entry["Highlights"]:
                st.write(f"- {highlight}")
            st.write("**Areas to strengthen:**")
            for tip in entry["Improvements"]:
                st.write(f"- {tip}")
            st.write(f"[View on LinkedIn]({entry['LinkedIn URL']})")

    st.markdown("---")
    st.caption(
        "This demo uses a curated LinkedIn-style dataset. Replace `data/sample_jobs.json` with live search results to connect it to production feeds."
    )


if __name__ == "__main__":
    main()
