# Suggested Report Chapter Outline (Final Year Project)

Use this map to turn `FINAL_YEAR_PROJECT_DOCUMENTATION.md` into your university report. Copy sections into Word/LaTeX and add screenshots.

| Report chapter | Source in technical doc | What to add yourself |
|----------------|-------------------------|----------------------|
| **Cover page** | Title on doc cover | Roll no., supervisor, department, date |
| **Declaration / Certificate** | — | University template |
| **Acknowledgement** | — | Your text |
| **Abstract** | Section 1 | 150–250 words if limit given |
| **Chapter 1: Introduction** | Sections 2, 3, 4 | Motivation, project category |
| **Chapter 2: Literature Review** | Section 6 | 5–10 papers with citations |
| **Chapter 3: System Analysis** | Sections 5, 7, 8 | Use case diagram, actors |
| **Chapter 4: System Design** | Sections 8, 9, 10, 11 | Figures: architecture, sequence, UI wireframes |
| **Chapter 5: Implementation** | Sections 11–14, 15 | Code snippets, module screenshots |
| **Chapter 6: Testing** | Section 18 | Test tables, eval output |
| **Chapter 7: Results & Discussion** | Section 18 + demo | Sample Q&A from your PDF |
| **Chapter 8: Conclusion & Future Work** | Sections 20, 21 | |
| **References** | Section 22 | IEEE/APA format |
| **Appendices** | Section 23 | `.env` example, user manual |

## Figures checklist for UI / design chapter

1. System architecture diagram (Mermaid export or redraw in draw.io)  
2. RAG ingestion sequence diagram  
3. Q&A sequence diagram  
4. Streamlit main screen — empty state  
5. Streamlit main screen — with answer  
6. Fine-tuning pipeline flowchart  
7. Directory / component diagram  

## Viva demo script (5–8 minutes)

1. Show `.env` and explain Groq vs Ollama (30 s)  
2. Run `streamlit run main.py` (30 s)  
3. Upload PDF, ask one question answerable from text (2 min)  
4. Ask one question **not** in PDF — show refusal (1 min)  
5. Open `rag_core.py` — point to retrieve + prompt (1 min)  
6. *(Optional)* Show `training/` folder and explain QLoRA path (2 min)  