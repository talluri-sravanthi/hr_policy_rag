# Problem statement: HR Policy Assistant (RAG)

Build a secure question-answering assistant for employees about the company's HR policy documents (PDF).

## Functional requirements
1. Ingest HR policy PDFs, split them into chunks and store their embeddings in a vector store.
2. Answer employee questions using retrieval-augmented generation (RAG): retrieve the most relevant chunks and let an LLM answer only from them.
3. Every answer must cite the source document and page it came from.
4. If the documents do not contain the answer, the assistant must say it does not know instead of guessing.
5. Orchestrate the question-answering steps as an agent workflow (e.g. LangGraph).
6. Expose the assistant through a REST API.

## Non-functional requirements
7. Guardrails: limit input size, detect prompt-injection attempts, mask personal data (emails, phone numbers) and keep the assistant on HR topics only.
8. Security: users log in with a password (stored hashed) and a second factor (TOTP authenticator app); lock the account after repeated failed attempts. No secrets in code.
9. Observability: trace every LLM call and workflow step with Arize Phoenix and log requests with a request id.
10. Quality: automated tests for guardrails and authentication, a README with setup steps, and CI.
