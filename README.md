1. LLM Pratikleri
    1. Projenin Oluşturulması ve sanal ortam
        python3 -m venv venv
        macOS/Linux: source venv/bin/activate
        Windows: venv\Scripts\activate
    2. kütüphane kurulması
        langchain
        langchain-google-genai
        python-dotenv
        pip install -r requirements.txt
    3. gemini api key: 
            .env GOOGLE_API_KEY=
    4. ilk gemini çağırısı yapılması

2. RAG
    1. Proje Yapısı 
        mil_std_document.py
        create_vector_db.py
        rag.py
    2. kütüphane kur
        langchain
        langchain-google-genai
        langchain-community
        langchain-text-splitters
        faiss-cpu
        python-dotenv
    3. mil-std dökümanı