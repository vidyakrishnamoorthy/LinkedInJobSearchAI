# LinkedIn Job Search AI

Resume-aware Streamlit app that ingests a CV, reconstructs recent role history, surfaces certifications/projects/publications, and ranks LinkedIn-style openings with confidence, likability, and tailored coaching.

## What It Does
- **Resume ingestion** – Upload PDF/DOCX/TXT (or use the sample). Parser extracts role timeline (newest → oldest), degree, skills, certifications, projects, and publications.
- **Industry benchmarking** – Cross-references the resume with the curated job feed (`data/sample_jobs.json`) to highlight the five most requested skills for similar roles and the five most explicit skills the candidate lists.
- **Credential spotlight** – Displays top certifications, notable projects (incl. Personal Projects), and publications plus feeds them into AI summarization so strengths/improvement tips stay grounded.
- **Role matching** – Scores each job on weighted title alignment (decays for older roles), skill overlap, and education fit, then lists confidence %, employee likability, salary, and AI-generated gap advice.
- **AI resume coach** – Produces five strengths and five improvement areas plus job-specific uplift tips using the OpenAI Responses API (falls back to heuristics if the key/model is unavailable).

## Getting Started
1. (Optional) create/activate a virtualenv.
2. Install deps:
   ```bash
   pip install -r requirements.txt
   ```
3. Provide your OpenAI key via `.env` (`OPENAI_API_KEY=...`) or environment variable.
4. Launch the app:
   ```bash
   streamlit run app.py
   ```
5. Upload a resume or toggle the built-in sample, optionally add context in the sidebar, and review the dashboard + matched roles.

## Customizing the Job Feed
1. Edit `data/sample_jobs.json` (same schema: id, title, company, location, company_likability, min_education, last_role_targets, skills, highlights, linkedin_url, salary_range).
2. Restart/reload Streamlit; the app will automatically:
   - Weight fuzzy title matching toward the newest resume roles while still considering older roles.
   - Aggregate skills from relevant jobs to derive the “industry focus” top 5 list.
   - Compare those to resume skill frequencies to expose gaps.
   - Thread certifications, Projects/Personal Projects, and publications into the AI prompts so coaching references the candidate’s artifacts and portfolio keywords inform matching.
3. Adjust heuristic weights or add fields (geo, compensation tiers, interview score) inside `app.py` if your dataset provides them.

## Testing / Tooling
- Static check:
  ```bash
  python -m py_compile app.py
  ```
- Run Streamlit (best “test” because it exercises parsing + AI calls):
  ```bash
  streamlit run app.py
  ```

## Next Steps / Ideas
1. Replace the static JSON with a live LinkedIn/ATS feed.
2. Swap heuristics for embedding search or a profile graph to match roles.
3. Persist user feedback to fine-tune weights and promote personally relevant jobs.
4. Generate outreach emails or interview prep notes from the same resume/job context.
