# Security Policy

## Supported Versions

This project is currently in active development. Only the latest version is supported.

| Version | Supported |
|--------|-----------|
| main   | ✅        |
| older  | ❌        |

---

## Reporting a Vulnerability

If you discover a security issue, please do not open a public issue.

Instead, report it privately via:
- GitHub Security Advisories (if enabled), or
- Direct contact with the repository owner

---

## Security Considerations

This project is a local Retrieval-Augmented Generation (RAG) system and may involve:

### 1. API Key Security
- The project uses the OpenAI API
- Never commit your API key to the repository
- Store secrets using environment variables (`OPENAI_API_KEY`) or `.env` files
- Ensure `.env` is included in `.gitignore`

---

### 2. Local Data Storage
- All notes, embeddings, and indexes are stored locally in the `data/` directory
- This may include user-provided text input
- Do not share or upload the `data/` folder if it contains sensitive information

---

### 3. Input Safety
- User inputs are sent to an external LLM (OpenAI)
- Avoid entering sensitive personal or confidential data into the system

---

### 4. Dependencies
- This project depends on third-party libraries such as:
  - FAISS
  - SentenceTransformers
  - OpenAI SDK
  - Scikit-learn
- Ensure dependencies are installed from trusted sources only:
  ```bash
  pip install -r requirements.txt
