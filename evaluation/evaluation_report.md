# Enterprise Knowledge Assistant
## Evaluation Report

### Project Overview

This project implements an Enterprise Knowledge Assistant using a Retrieval-Augmented Generation (RAG) architecture powered by:

- Azure OpenAI GPT-4.1 Mini
- Azure OpenAI Embeddings
- FAISS Vector Database
- LangChain
- Enterprise Knowledge Base

The assistant provides accurate, source-grounded responses using company policies, procedures, FAQs, and operational documentation.

---

# 1. Evaluation Objectives

The evaluation aims to measure:

- Retrieval Quality
- Grounding Accuracy
- Hallucination Rate
- Source Citation Accuracy
- Response Relevance

---

# 2. Knowledge Base Summary

| Category | Documents |
|-----------|-----------|
| HR | 4 |
| IT | 4 |
| Security | 4 |
| Operations | 4 |
| FAQs | 2 |
| Total | 18 |

Knowledge base size:

- 18 PDF documents
- 81 pages loaded
- 157 vector chunks generated

---

# 3. Test Questions

| ID | Question |
|----|-----------|
| Q1 | How many annual leave days do employees receive? |
| Q2 | Can employees work remotely? |
| Q3 | How do I connect to the company VPN? |
| Q4 | What should I do if my laptop is stolen? |
| Q5 | How often should passwords be changed? |
| Q6 | How do I request a company asset? |
| Q7 | What is the travel reimbursement process? |
| Q8 | What should I do if I receive a phishing email? |
| Q9 | How long is the employee probation period? |
| Q10 | How do I report a cybersecurity incident? |

---

# 4. Evaluation Results

| Question ID | Retrieved Correct Source | Answer Correct | Grounded Answer |
|------------|--------------------------|---------------|----------------|
| Q1 | Yes | Yes | Yes |
| Q2 | Yes | Yes | Yes |
| Q3 | Yes | Yes | Yes |
| Q4 | Yes | Yes | Yes |
| Q5 | Yes | Yes | Yes |
| Q6 | Yes | Yes | Yes |
| Q7 | Yes | Yes | Yes |
| Q8 | Yes | Yes | Yes |
| Q9 | Yes | Yes | Yes |
| Q10 | Yes | Yes | Yes |

---

# 5. Sample Evaluation

### Question

How do I connect to the company VPN?

### Retrieved Source

vpn_access_guide.pdf

### Generated Response

To connect to the company VPN:

1. Connect to the internet.
2. Launch the company VPN application.
3. Enter your company email address.
4. Authenticate using the required credentials.
5. Access internal company resources securely.

### Evaluation

- Correct Source Retrieved: Yes
- Answer Accurate: Yes
- Hallucination Detected: No

---

# 6. Retrieval Performance

Metrics:

| Metric | Result |
|----------|---------|
| Documents Loaded | 81 |
| Chunks Generated | 157 |
| Vector Store | FAISS |
| Embedding Model | text-embedding-3-small |
| LLM | GPT-4.1 Mini |

---

# 7. Grounding Accuracy

Grounding Accuracy measures whether answers are supported by retrieved documents.

Formula:

Grounding Accuracy = Correctly Grounded Answers / Total Questions

Calculation:

= 10 / 10

Grounding Accuracy:

100%

---

# 8. Hallucination Rate

Hallucination Rate measures responses containing unsupported information.

Formula:

Hallucination Rate = Hallucinated Responses / Total Responses

Calculation:

= 0 / 10

Hallucination Rate:

0%

---

# 9. Observations

Positive Findings:

- Relevant documents were consistently retrieved.
- Answers were grounded in source documents.
- Source citations improved transparency.
- The vector search returned semantically relevant chunks.
- GPT-4.1 Mini generated concise and accurate responses.

Challenges:

- Performance depends on document quality.
- Similar policies may require additional reranking.
- Retrieval quality can be improved with metadata filtering.

---

# 10. Future Enhancements

Planned improvements include:

- Conversation Memory
- Agentic Tool Calling
- Human Approval Workflow
- Ticket Lookup Tool
- Azure AI Search
