from langchain.text_splitter import RecursiveCharacterTextSplitter

def chunk_document(text, chunk_size=2000, overlap=200):
    """
    تقسيم المستند الطويل إلى أجزاء (Chunks) لتجنب تجاوز نافذة السياق لنموذج LLM.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=overlap
    )
    chunks = splitter.split_text(text)
    return chunks

if __name__ == "__main__":
    sample_text = "هذا نص تجريبي طويل لاختبار عملية التقسيم الخاصة بالمشروع... " * 50
    chunks = chunk_document(sample_text)
    print(f"تم تقسيم النص بنجاح إلى {len(chunks)} جزءاً.")
