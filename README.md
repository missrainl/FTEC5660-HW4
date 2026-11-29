# FTEC5660 Homework 4

**Name:** Li Siyu
**Student ID:** 1155263106

## 1. My RAG System

I built a RAG system to answer questions about company reports. It reads HTML files, converts tables into text, and splits reports into smaller chunks. Each chunk keeps information such as the company name, year, and document type.

When a user asks a question, the system finds the related company and year, searches for useful information using BM25, and returns the most relevant passages. It also checks whether enough evidence is available before generating an answer.

### Pipeline

```mermaid
graph TD
    A[HTML Reports] --> B[Read Documents]
    B --> C[Convert Tables]
    C --> D[Split into Chunks]
    D --> E[BM25 Search]
    F[User Question] --> G[Understand Question]
    G --> H[Filter Documents]
    E --> H
    H --> I[Find Top 5 Results]
    I --> J{Enough Evidence?}
    J -->|Yes| K[Generate Answer]
    J -->|No| L[Return NOT_FOUND]
```

## 2. Task 5: Ablation Study

I tested six versions of the RAG system using the same public test set. I started with a basic version and added one improvement at a time.

| Version | Improvement | Recall@5 | Answer Accuracy | Score |
|---|---|---:|---:|---:|
| B0 | Basic RAG | 4.35% | 35.0% | 12.00 |
| V1 | Table-to-text | 6.52% | 28.3% | 18.67 |
| V2 | Better chunking | 26.09% | 43.3% | 28.67 |
| V3 | Metadata filtering | 69.57% | 75.0% | 59.48 |
| V4 | Finance-related keywords | 100% | 100% | 72.14 |
| V5 | Abstention | 100% | 100% | 75.00 |

### Results and Discussion

The results show that each improvement helped the system in a different way. Table-to-text kept financial values together with their labels, while better chunking helped the system find more useful information.

Metadata filtering made a big difference because it helped the system focus on the correct company and year. Finance-related keywords further improved retrieval accuracy. Finally, the abstention rule helped the system avoid answering questions when there was not enough information.

V5 achieved 75/75 on the public test set. This shows that the improvements worked well together.

### Error Analysis

The basic version often retrieved irrelevant information. Some questions were difficult because different companies and financial years had similar information. After adding metadata filtering and better keyword matching, these problems were reduced. The final version correctly handled all questions in the public test set, although it may still face difficulties with new companies or different question wording.

## 3. Task 6: Reflection

In a world with powerful AI agents, I want to be a thoughtful and responsible person who keeps learning instead of depending on AI for everything. I still want to build a career in technology and business and improve my communication skills. Beyond productivity, I hope people see me as honest, reliable and considerate. I am willing to spend time understanding difficult ideas and learning from mistakes, because this helps me develop my own judgement. Critical thinking, empathy, communication and teamwork will still matter. I will define myself by my values, relationships and choices, not only by what I can produce. Starting tomorrow, I will use AI to support my learning, check its answers and make more effort to solve problems myself.


## 4. How to Run

Install the required packages and set the DeepSeek API key in a local `.env` file.

Run the program with:

```powershell
python hw4.py --data-folder public_test
```

Do not upload the `.env` file or API key to GitHub.