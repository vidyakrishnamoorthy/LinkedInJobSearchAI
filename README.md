# LinkedIn Job Search AI

Streamlit prototype that ingests a resume, infers the most recent role and education, and ranks LinkedIn-style openings with confidence scores, company likability, and personalized improvement ideas.

## Features
- Upload PDF, DOCX, or TXT resumes (or use the built-in sample profile).
- Heuristic parsing for latest role title, highest degree, and explicit skills.
- Curated LinkedIn-style dataset (`data/sample_jobs.json`) scored on role fit, skills overlap, and education match.
- Confidence %, employee-reported likability, salary band, and three growth suggestions per role.

## Getting Started
1. Create a virtual environment (optional).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```
4. Upload your resume or toggle the sample profile, optionally add context, and review the ranked opportunities.

## Customizing the Job Feed
Drop fresh job data into `data/sample_jobs.json` using the same schema (title, company, skills, role targets, education, etc.). The app automatically:
- Parses the candidate’s entire role history (newest → oldest) and weights fuzzy matching toward recent titles.
- Compares resume skill frequencies against the aggregated skills from your jobs to highlight industry focus areas.
- Generates AI-backed resume strengths/improvements plus role-specific gap tips.

Adjust the heuristics in `app.py` to incorporate additional metadata (comp bands, locations, teams) or to tweak the weighting of role recency, skill overlap, and education.

## Testing
Add a file env with your openAI key OPENAI_API_KEY

Basic syntax check:
```bash
python -m py_compile app.py
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
Run the Streamlit app to exercise the full flow interactively.

## Next Ideas
- Hook up to a live LinkedIn or internal job feed via API / scraping pipeline.
- Swap heuristics with an LLM or embedding model for richer skill extraction.
- Persist user history and feedback to personalize recommendations.
- Add export/sharing of tailored outreach notes.
