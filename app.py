import gradio as gr
from rag_pipeline import load_rag_chain

qa_chain = load_rag_chain()

def answer_question(question):
    if not question.strip():
        return "Please ask a question.", "No query provided."
    
    try:
        result = qa_chain.invoke({"query": question})
        answer = result["result"].strip()
        
        # Format sources with clear separation
        source_docs = result.get("source_documents", [])
        if source_docs:
            sources = "\n\n──────────────\n".join(
                f"📄 **Source {i+1}**:\n{doc.page_content.strip()}"
                for i, doc in enumerate(source_docs)
            )
        else:
            sources = "⚠️ No relevant documents retrieved."
            
        return answer, sources
        
    except Exception as e:
        return f"Error: {str(e)}", "Failed to retrieve sources."

with gr.Blocks(title="Enterprise Q&A Assistant (Flan-T5 + RAG)") as demo:
    gr.Markdown("## 🏢 Enterprise Q&A Assistant")
    gr.Markdown("Ask domain-specific questions about policies, onboarding, security, and more.")

    with gr.Row():
        question = gr.Textbox(
            label="Your Question",
            placeholder="e.g., What is the remote work policy?",
            scale=5
        )
        submit_btn = gr.Button("🔍 Submit", scale=1)

    with gr.Row():
        answer = gr.TextArea(
            label="Answer",
            interactive=False,
            autoscroll=False,
            lines=3,      
            max_lines=20  
        )
    
    with gr.Row():
        sources = gr.TextArea(
            label="Retrieved Context (Sources)",
            interactive=False,
            autoscroll=False,
            lines=4,
            max_lines=30
        )

    submit_btn.click(
        fn=answer_question,
        inputs=question,
        outputs=[answer, sources],
        api_name="answer"
    )

    gr.Markdown("💡 Tip: The answer is generated **only from the retrieved documents** to reduce hallucination.")

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)