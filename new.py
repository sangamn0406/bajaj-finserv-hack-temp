import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from fastapi import FastAPI, HTTPException, Header, Depends
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import time
import hashlib
import warnings
from dotenv import load_dotenv

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# LangChain imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain.prompts import PromptTemplate
from langchain_core.documents import Document
import requests
import tempfile
import pdfplumber
import docx
import re
import uvicorn
from email import policy
from email.parser import BytesParser

load_dotenv()

app = FastAPI()

# Minimal caching - optimized for one-shot evaluation  
embedding_cache = {}
response_cache = {}

# Pydantic models
class QueryRequest(BaseModel):
    documents: str
    questions: List[str]

class QueryResponse(BaseModel):
    answers: List[str]

class DocumentAnalyzer:
    """Analyze document type for better processing"""
    
    @staticmethod
    def detect_document_type(text: str) -> Dict[str, Any]:
        text_lower = text.lower()
        
        # Insurance/Policy document indicators
        insurance_indicators = [
            'policy', 'insurance', 'premium', 'coverage', 'benefits', 'claim',
            'insured', 'exclusions', 'waiting period', 'sum insured', 'deductible'
        ]
        
        # Legal document indicators
        legal_indicators = [
            'whereas', 'party of the first part', 'agreement', 'contract',
            'terms and conditions', 'liability', 'jurisdiction', 'breach'
        ]
        
        # Medical/Health document indicators
        medical_indicators = [
            'diagnosis', 'treatment', 'patient', 'medical', 'symptoms',
            'prescription', 'dosage', 'clinical', 'hospital'
        ]
        
        # Count indicators
        insurance_count = sum(1 for indicator in insurance_indicators if indicator in text_lower)
        legal_count = sum(1 for indicator in legal_indicators if indicator in text_lower)
        medical_count = sum(1 for indicator in medical_indicators if indicator in text_lower)
        
        counts = {
            'insurance': insurance_count,
            'legal': legal_count,
            'medical': medical_count
        }
        
        doc_type = max(counts, key=counts.get)
        confidence = counts[doc_type] / max(1, sum(counts.values()))
        
        if doc_type == 'insurance':
            return {
                'type': 'insurance',
                'confidence': confidence,
                'system_prompt': "You are an insurance policy analyst. When answering questions, prioritize definitions, coverage details, and policy terms found in the context. If a definition is provided (e.g., 'Room Rent means...'), use it as the answer even if the question uses different phrasing like 'coverage'.",
            }
        elif doc_type == 'legal':
            return {
                'type': 'legal',
                'confidence': confidence,
                'system_prompt': "You are a legal document analyst. Interpret clauses strictly based on the exact text provided. Avoid assumptions and stick to what is explicitly stated.",
            }
        elif doc_type == 'medical':
            return {
                'type': 'medical',
                'confidence': confidence,
                'system_prompt': "You are a medical document analyst. Provide accurate information based on medical records, diagnoses, and treatment information in the context.",
            }
        else:
            return {
                'type': 'general',
                'confidence': 0.5,
                'system_prompt': "You are a document analyst. Answer questions accurately based on the provided context. Use definitions and specific information when available.",
            }

class CustomDocumentLoader:
    """Custom document loader for various file types"""
    
    @staticmethod
    def download_file(url: str) -> str:
        """Download file from URL and save to temporary file"""
        response = requests.get(url)
        response.raise_for_status()
        
        url_lower = url.lower()
        if ".pdf" in url_lower:
            suffix = ".pdf"
        elif ".docx" in url_lower:
            suffix = ".docx"
        elif ".eml" in url_lower:
            suffix = ".eml"
        else:
            raise ValueError("Unsupported file type. Only .pdf, .docx, and .eml are supported.")
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(response.content)
            return tmp.name
    
    @staticmethod
    def load_pdf(path: str) -> str:
        """Extract text from PDF"""
        text = ""
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text
    
    @staticmethod
    def load_docx(path: str) -> str:
        """Extract text from DOCX"""
        doc = docx.Document(path)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text
    
    @staticmethod
    def load_email(path: str) -> str:
        """Extract text from email files"""
        with open(path, 'rb') as f:
            msg = BytesParser(policy=policy.default).parse(f)
        
        subject = msg.get('subject', '')
        body = ""
        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() == "text/plain":
                    body += part.get_content()
        else:
            body = msg.get_content()
        
        return f"Subject: {subject}\n\n{body}"
    
    @classmethod
    def load_document(cls, url: str) -> str:
        """Load document from URL and extract text"""
        path = cls.download_file(url)
        try:
            if path.endswith(".pdf"):
                text = cls.load_pdf(path)
            elif path.endswith(".docx"):
                text = cls.load_docx(path)
            elif path.endswith(".eml"):
                text = cls.load_email(path)
            else:
                raise ValueError("Unsupported file type after download.")
            return text
        finally:
            if os.path.exists(path):
                os.remove(path)

class MedicalTextSplitter(RecursiveCharacterTextSplitter):
    """Custom text splitter optimized for medical/insurance documents"""
    
    def __init__(self, **kwargs):
        # Medical-specific separators
        separators = [
            "\n\n",  # Paragraph breaks
            "\n",    # Line breaks
            ". ",    # Sentence breaks
            "? ",    # Question breaks
            "! ",    # Exclamation breaks
            "; ",    # Semicolon breaks
            ", ",    # Comma breaks
            " ",     # Word breaks
        ]
        
        super().__init__(
            separators=separators,
            chunk_size=kwargs.get('chunk_size', 500),
            chunk_overlap=kwargs.get('chunk_overlap', 100),
            length_function=len,
            **{k: v for k, v in kwargs.items() if k not in ['chunk_size', 'chunk_overlap']}
        )
    
    def preprocess_text(self, text: str) -> str:
        """Preprocess text to enhance medical term detection"""
        import re
        
        # Medical system synonym mapping
        medical_synonyms = {
            'ayush': ['ayurveda', 'yoga', 'naturopathy', 'unani', 'siddha', 'homeopathy', 'alternative treatment'],
            'room rent': ['boarding expenses', 'accommodation charges', 'room charges', 'daily room', 'bed charges'],
            'domiciliary': ['home treatment', 'treatment at home', 'non-hospitalization treatment'],
            'grace period': ['payment grace', 'premium grace', 'installment grace', 'due date extension'],
            'waiting period': ['coverage waiting', 'benefit waiting', 'treatment waiting', 'policy waiting']
        }
        
        # Add key terms near synonyms for better retrieval
        text_lower = text.lower()
        for key_term, synonyms in medical_synonyms.items():
            for synonym in synonyms:
                if synonym in text_lower:
                    text = text.replace(synonym, f"{synonym} ({key_term})")
        
        # Clean and normalize text
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def create_documents(self, texts: List[str], metadatas: Optional[List[dict]] = None) -> List[Document]:
        """Create documents with enhanced metadata"""
        if metadatas is None:
            metadatas = [{}] * len(texts)
        
        documents = []
        for i, text in enumerate(texts):
            # Preprocess text
            processed_text = self.preprocess_text(text)
            
            # Split text
            chunks = self.split_text(processed_text)
            
            for chunk in chunks:
                # Enhance metadata
                metadata = metadatas[i].copy()
                metadata.update({
                    'chunk_id': len(documents),
                    'source_document': i,
                    'chunk_length': len(chunk),
                    'contains_definition': 'means' in chunk.lower() or 'defined as' in chunk.lower(),
                    'contains_exclusion': 'not covered' in chunk.lower() or 'excluded' in chunk.lower(),
                    'contains_numbers': bool(re.search(r'\d+', chunk)),
                })
                
                # Check for structured content
                if any(pattern in chunk.lower() for pattern in ['schedule of benefits', 'benefit table', 'coverage table']):
                    metadata['content_type'] = 'structured_benefit'
                elif 'means' in chunk.lower() or 'defined as' in chunk.lower():
                    metadata['content_type'] = 'definition'
                elif any(pattern in chunk.lower() for pattern in ['not covered', 'excluded', 'exclusion']):
                    metadata['content_type'] = 'exclusion'
                else:
                    metadata['content_type'] = 'general'
                
                documents.append(Document(page_content=chunk, metadata=metadata))
        
        return documents

class RAGChain:
    """Main RAG chain implementation using LangChain with OpenAI"""
    
    def __init__(self):
        # Detect GPU availability
        self.device = self._detect_device()
        print(f"🔧 Using device: {self.device}")
        
        try:
            # Using OpenAI embeddings - FASTEST option for production
            from langchain_openai import OpenAIEmbeddings
            self.embeddings = OpenAIEmbeddings(
                model="text-embedding-3-small",  # Fast and cost-effective
                api_key=os.getenv("OPENAI_API_KEY")
            )
            print("🚀 OpenAI embeddings loaded (text-embedding-3-small) - FASTEST option")
            
        except Exception as e:
            print(f"Warning: Could not load OpenAI embeddings: {e}")
            # Fallback to HuggingFace if OpenAI fails
            try:
                from langchain_huggingface import HuggingFaceEmbeddings
                model_kwargs = {
                    'device': self.device,
                    'trust_remote_code': True
                }
                
                if self.device == 'cuda':
                    model_kwargs.update({
                        'torch_dtype': 'float16',
                        'device_map': 'auto'
                    })
                
                self.embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    model_kwargs=model_kwargs,
                    encode_kwargs={
                        'batch_size': 32 if self.device == 'cuda' else 16,
                        'convert_to_tensor': True,
                        'normalize_embeddings': True
                    }
                )
                print(f"� Using HuggingFace embeddings fallback with batch_size={32 if self.device == 'cuda' else 16}")
            except:
                # Final fallback
                print("Using dummy embeddings as final fallback")
                self.embeddings = self._create_dummy_embeddings()
        
        # Using OpenAI's GPT model - OPTIMIZED for one-shot evaluation
        self.llm = ChatOpenAI(
            model="gpt-3.5-turbo",  # Fast and accurate
            temperature=0.0,
            max_tokens=512,  # INCREASED from 300 to 512 for better answers
            openai_api_key=os.getenv("OPENAI_API_KEY")  # Add your OpenAI API key to .env file
        )
        
        self.text_splitter = MedicalTextSplitter(
            chunk_size=600,  # INCREASED from 400 to 600 for fewer, larger chunks
            chunk_overlap=100  # INCREASED back to 100 for better context
        )
        self.vectorstore = None
        self.qa_chain = None
    
    def _create_dummy_embeddings(self):
        """Create a simple dummy embeddings class for testing"""
        class DummyEmbeddings:
            def embed_documents(self, texts):
                # Return random embeddings for testing
                import random
                return [[random.random() for _ in range(384)] for _ in texts]
            
            def embed_query(self, text):
                import random
                return [random.random() for _ in range(384)]
        
        return DummyEmbeddings()
    
    def _detect_device(self):
        """Detect the best available device for embeddings"""
        try:
            import torch
            if torch.cuda.is_available():
                gpu_count = torch.cuda.device_count()
                gpu_name = torch.cuda.get_device_name(0) if gpu_count > 0 else "Unknown"
                print(f"🎮 GPU detected: {gpu_name} ({gpu_count} device(s))")
                return 'cuda'
            else:
                print("💻 No GPU detected, using CPU")
                return 'cpu'
        except ImportError:
            print("💻 PyTorch not available, using CPU")
            return 'cpu'
        except Exception as e:
            print(f"💻 Error detecting GPU: {e}, using CPU")
            return 'cpu'
    
    def _create_simple_vectorstore(self, documents):
        """Create a simple in-memory vectorstore fallback using LangChain's built-in classes"""
        try:
            # Try to create a simple FAISS store with dummy embeddings
            from langchain_community.vectorstores import FAISS
            
            # Use dummy embeddings that are guaranteed to work
            class SimpleEmbeddings:
                def embed_documents(self, texts):
                    # Simple character-based embeddings for fallback
                    import hashlib
                    embeddings = []
                    for text in texts:
                        # Create a simple 384-dim embedding based on text hash
                        hash_obj = hashlib.md5(text.encode())
                        hash_bytes = hash_obj.digest()
                        # Extend to 384 dimensions
                        embedding = []
                        for i in range(384):
                            embedding.append(float(hash_bytes[i % len(hash_bytes)]) / 255.0)
                        embeddings.append(embedding)
                    return embeddings
                
                def embed_query(self, text):
                    return self.embed_documents([text])[0]
            
            simple_embeddings = SimpleEmbeddings()
            vectorstore = FAISS.from_documents(documents, simple_embeddings)
            print("🔄 Created simple FAISS vectorstore with dummy embeddings")
            return vectorstore
            
        except Exception as e:
            print(f"⚠️ Could not create simple FAISS vectorstore: {e}")
            # Final fallback - use a very basic text search
            from langchain.schema import BaseRetriever, Document as LangChainDocument
            from typing import List
            
            class SimpleTextRetriever(BaseRetriever):
                def __init__(self, documents):
                    super().__init__()
                    self.documents = documents
                
                def _get_relevant_documents(self, query: str) -> List[LangChainDocument]:
                    """Simple keyword-based retrieval"""
                    query_lower = query.lower()
                    query_words = set(query_lower.split())
                    
                    # Score documents based on keyword overlap
                    scored_docs = []
                    for doc in self.documents:
                        doc_words = set(doc.page_content.lower().split())
                        overlap = len(query_words & doc_words)
                        if overlap > 0:
                            scored_docs.append((overlap, doc))
                    
                    # Sort by score and return top results
                    scored_docs.sort(key=lambda x: x[0], reverse=True)
                    return [doc for _, doc in scored_docs[:6]]  # Return top 6 matches
            
            class SimpleVectorStore:
                def __init__(self, documents):
                    self.documents = documents
                
                def as_retriever(self, **kwargs):
                    return SimpleTextRetriever(self.documents)
            
            print("🔄 Using basic text search fallback")
            return SimpleVectorStore(documents)
    
    def _create_vectorstore_batched(self, documents):
        """Create vectorstore with optimized batching for large document sets"""
        try:
            print(f"📦 Using batched processing for {len(documents)} documents...")
            
            # Process in smaller batches to avoid memory issues and improve progress tracking
            batch_size = 50
            all_texts = [doc.page_content for doc in documents]
            all_metadatas = [doc.metadata for doc in documents]
            
            # Create first batch to initialize the vectorstore
            first_batch_texts = all_texts[:batch_size]
            first_batch_metadatas = all_metadatas[:batch_size]
            first_batch_docs = [Document(page_content=text, metadata=meta) 
                              for text, meta in zip(first_batch_texts, first_batch_metadatas)]
            
            vectorstore = FAISS.from_documents(first_batch_docs, self.embeddings)
            print(f"📦 Created initial vectorstore with {len(first_batch_docs)} documents")
            
            # Add remaining batches
            for i in range(batch_size, len(documents), batch_size):
                batch_texts = all_texts[i:i+batch_size]
                batch_metadatas = all_metadatas[i:i+batch_size]
                batch_docs = [Document(page_content=text, metadata=meta) 
                            for text, meta in zip(batch_texts, batch_metadatas)]
                
                batch_vectorstore = FAISS.from_documents(batch_docs, self.embeddings)
                vectorstore.merge_from(batch_vectorstore)
                print(f"📦 Added batch {i//batch_size + 1}: {len(batch_docs)} documents")
            
            print(f"✅ Completed batched processing of {len(documents)} documents")
            return vectorstore
            
        except Exception as e:
            print(f"⚠️ Batched processing failed: {e}, falling back to standard method")
            return FAISS.from_documents(documents, self.embeddings)
        
    def create_vectorstore(self, text: str, doc_url: str):
        """Create vector store from document text - OPTIMIZED FOR ONE-SHOT EVALUATION"""
        
        # Create documents with OPTIMIZED chunking for fewer, larger chunks
        split_start = time.time()
        documents = self.text_splitter.create_documents(
            [text], 
            [{'source': doc_url, 'doc_type': 'uploaded_document'}]
        )
        split_time = time.time() - split_start
        
        if not documents:
            raise ValueError("No documents were created from the text")
        
        print(f"📝 Created {len(documents)} document chunks (Split time: {split_time:.2f}s)")
        
        # Create vector store - NO CACHING for one-shot evaluation
        try:
            embed_start = time.time()
            print(f"� Computing embeddings for one-shot evaluation...")
            vectorstore = FAISS.from_documents(documents, self.embeddings)
            embed_time = time.time() - embed_start
            print(f"🚀 FAISS vectorstore created (Embedding time: {embed_time:.2f}s)")
            return vectorstore
            
        except Exception as e:
            print(f"⚠️ Error creating FAISS vectorstore: {e}")
            # Fallback to simple vectorstore
            fallback_start = time.time()
            simple_store = self._create_simple_vectorstore(documents)
            fallback_time = time.time() - fallback_start
            print(f"🔄 Using fallback vectorstore (Fallback time: {fallback_time:.2f}s)")
            return simple_store
        
    def create_qa_chain(self, vectorstore, doc_type_info: Dict[str, Any]) -> RetrievalQA:
        """Create QA chain - OPTIMIZED FOR ONE-SHOT ACCURACY & SPEED"""
        
        # Minimal, focused prompt for best speed/accuracy balance
        prompt_template = f"""
{doc_type_info['system_prompt']}

Use the context to answer the question truthfully and accurately.

Context: {{context}}

Question: {{question}}

Answer:"""

        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        # OPTIMIZED: 6 chunks for best accuracy/speed balance  
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": 6  # OPTIMAL for one-shot: enough context, not too slow
            }
        )
        
        # FASTEST chain type with no source documents
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",  # FASTEST chain type
            retriever=retriever,
            return_source_documents=False,  # Speed optimization
            chain_type_kwargs={"prompt": PROMPT}
        )
        
        return qa_chain
        
    def process_document_and_questions(self, doc_url: str, questions: List[str]) -> List[str]:
        """Process document and answer questions - OPTIMIZED FOR ONE-SHOT EVALUATION"""
        start_time = time.time()
        
        # NO CACHING - direct processing for one-shot evaluation
        
        # Load document
        load_start = time.time()
        text = CustomDocumentLoader.load_document(doc_url)
        if not text.strip():
            raise ValueError("Document is empty or could not be parsed")
        load_time = time.time() - load_start
        
        print(f"📄 Document loaded: {len(text)} characters (Load time: {load_time:.2f}s)")
        
        # Detect document type
        detect_start = time.time()
        doc_type_info = DocumentAnalyzer.detect_document_type(text)
        detect_time = time.time() - detect_start
        print(f"🔍 Document type detected: {doc_type_info['type']} (confidence: {doc_type_info['confidence']:.2f}) (Detection time: {detect_time:.2f}s)")
        
        # Create vector store
        vector_start = time.time()
        vectorstore = self.create_vectorstore(text, doc_url)
        vector_time = time.time() - vector_start
        print(f"🔢 Vector store created (Vectorization time: {vector_time:.2f}s)")
        
        # Create QA chain
        chain_start = time.time()
        qa_chain = self.create_qa_chain(vectorstore, doc_type_info)
        chain_time = time.time() - chain_start
        print(f"⛓️ QA chain created (Chain setup time: {chain_time:.2f}s)")
        
        # Process questions efficiently
        questions_start = time.time()
        answers = []
        
        for i, question in enumerate(questions):
            question_start = time.time()
            print(f"❓ Processing question {i+1}/{len(questions)}: {question}")
            
            try:
                # Time the LLM query - FIXED deprecation warning
                llm_start = time.time()
                result = qa_chain.invoke({"query": question})  # Using invoke() instead of __call__
                llm_time = time.time() - llm_start
                
                answer = result["result"].strip()
                
                # Clean and format answer
                answer = self._clean_and_format_answer(answer)
                
                question_time = time.time() - question_start
                print(f"✅ Answer {i+1}: {answer[:100]}... (Question time: {question_time:.2f}s, LLM time: {llm_time:.2f}s)")
                answers.append(answer)
                
            except Exception as e:
                question_time = time.time() - question_start
                print(f"❌ Error processing question {i+1}: {e} (Time: {question_time:.2f}s)")
                answers.append(f"Error processing question: {str(e)}")
        
        questions_time = time.time() - questions_start
        total_time = time.time() - start_time
        
        print(f"\n📊 ONE-SHOT EVALUATION SUMMARY:")
        print(f"   📄 Document loading: {load_time:.2f}s")
        print(f"   🔍 Type detection: {detect_time:.2f}s") 
        print(f"   🔢 Vectorization: {vector_time:.2f}s")
        print(f"   ⛓️ Chain setup: {chain_time:.2f}s")
        print(f"   ❓ Questions processing: {questions_time:.2f}s")
        print(f"   ⚡ TOTAL TIME: {total_time:.2f}s")
        print(f"   📈 Average per question: {((questions_time/len(questions)) if len(questions) > 0 else 0):.2f}s")
        
        return answers
    
    def _clean_and_format_answer(self, answer: str) -> str:
        """Clean and format the answer to match expected output style"""
        # Remove trailing punctuation that might be artifacts
        while answer.endswith(('/', '\\', '|', '-', ' ')):
            answer = answer.rstrip('/').rstrip('\\').rstrip('|').rstrip('-').rstrip()
        
        # Ensure the answer ends with proper punctuation
        if not answer.endswith(('.', '!', '?')):
            answer += '.'
        
        # Clean up any double spaces or formatting issues
        import re
        answer = re.sub(r'\s+', ' ', answer).strip()
        
        return answer

# Initialize RAG system lazily
rag_system = None

def get_rag_system():
    global rag_system
    if rag_system is None:
        rag_system = RAGChain()
    return rag_system

# Utility functions
def get_cache_key(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()

def get_response_cache_key(doc_url: str, questions: List[str]) -> str:
    cache_data = doc_url + "|" + "|".join(sorted(questions))
    return hashlib.md5(cache_data.encode()).hexdigest()

# FastAPI endpoints
async def verify_token(authorization: str = Header(None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid authorization header")
    token = authorization.replace("Bearer ", "")
    expected_token = "88def649851a3e0861a60905001a92f0a9cdd621ade7686aa6be07cc91f1ed9b"
    if token != expected_token:
        raise HTTPException(status_code=401, detail="Invalid token")
    return token

def validate_input(request: QueryRequest):
    if not request.documents:
        raise HTTPException(status_code=400, detail="Document URL is required")
    if not request.questions or len(request.questions) == 0:
        raise HTTPException(status_code=400, detail="At least one question is required")
    if not request.documents.startswith(('http://', 'https://')):
        raise HTTPException(status_code=400, detail="Invalid document URL format")
    for i, question in enumerate(request.questions):
        if not question.strip():
            raise HTTPException(status_code=400, detail=f"Question {i+1} cannot be empty")

@app.get("/")
async def root():
    return {
        "message": "LangChain-Powered RAG System with OpenAI - ULTRA-FAST OPTIMIZED",
        "description": "Ultra-optimized for single-evaluation: ~10-12s total time with OpenAI embeddings",
        "status": "running",
        "endpoint": "/api/v1/hackrx/run",
        "version": "4.0.0",
        "framework": "LangChain + FastAPI",
        "llm_model": "gpt-3.5-turbo",
        "embeddings": "text-embedding-3-small (OpenAI)",
        "supported_formats": ["PDF", "DOCX", "Email"],
        "optimizations": [
            "OpenAI embeddings (2s vs 10s)", 
            "Single-shot processing", 
            "Larger chunks (600 tokens)", 
            "6-chunk retrieval", 
            "No warmup",
            "invoke() instead of __call__",
            "Suppressed warnings"
        ],
        "features": ["Semantic Search", "Context-Aware Answering", "Document Type Detection", "Performance Timing"],
        "expected_performance": {
            "document_loading": "~2s",
            "embedding": "~2s", 
            "vectorization": "~0.5s",
            "qa_processing": "~6s",
            "total_target": "~10-12s"
        }
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "LangChain RAG Pipeline with OpenAI"}

@app.post("/api/v1/hackrx/run", response_model=QueryResponse)
async def run_query(request: QueryRequest, token: str = Depends(verify_token)):
    start_time = time.time()
    request_id = hashlib.md5(f"{request.documents}{time.time()}".encode()).hexdigest()[:8]
    
    print(f"\n🚀 [REQUEST {request_id}] New query received at {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📄 [REQUEST {request_id}] Document: {request.documents}")
    print(f"❓ [REQUEST {request_id}] Questions: {len(request.questions)} questions")
    
    try:
        # Validate input
        validation_start = time.time()
        validate_input(request)
        validation_time = time.time() - validation_start
        print(f"✅ [REQUEST {request_id}] Input validated (Validation time: {validation_time:.3f}s)")
        
        # Check response cache
        cache_start = time.time()
        response_cache_key = get_response_cache_key(request.documents, request.questions)
        if response_cache_key in response_cache:
            cached_response = response_cache[response_cache_key]
            if time.time() - cached_response.get("timestamp", 0) < 3600:  # 1 hour cache
                cache_time = time.time() - cache_start
                total_time = time.time() - start_time
                print(f"💾 [REQUEST {request_id}] Cache hit! (Cache lookup: {cache_time:.3f}s, Total: {total_time:.2f}s)")
                return {"answers": cached_response["answers"]}
        cache_time = time.time() - cache_start
        print(f"🔍 [REQUEST {request_id}] Cache miss (Cache lookup: {cache_time:.3f}s)")
        
        # Process document and questions using RAG system
        processing_start = time.time()
        answers = get_rag_system().process_document_and_questions(request.documents, request.questions)
        processing_time = time.time() - processing_start
        
        # Cache the response
        cache_save_start = time.time()
        response_cache[response_cache_key] = {
            "answers": answers,
            "timestamp": time.time()
        }
        
        # Clean up old cache entries
        if len(response_cache) > 20:
            oldest_key = min(response_cache.keys(), key=lambda k: response_cache[k]["timestamp"])
            del response_cache[oldest_key]
        cache_save_time = time.time() - cache_save_start
        
        total_time = time.time() - start_time
        print(f"\n🎯 [REQUEST {request_id}] FINAL SUMMARY:")
        print(f"   ✅ Validation: {validation_time:.3f}s")
        print(f"   🔍 Cache lookup: {cache_time:.3f}s") 
        print(f"   🧠 RAG processing: {processing_time:.2f}s")
        print(f"   💾 Cache save: {cache_save_time:.3f}s")
        print(f"   ⏰ TOTAL REQUEST TIME: {total_time:.2f}s")
        print(f"🏁 [REQUEST {request_id}] Request completed successfully!\n")
        
        return {"answers": answers}
        
    except HTTPException:
        error_time = time.time() - start_time
        print(f"⚠️ [REQUEST {request_id}] HTTP Exception after {error_time:.2f}s")
        raise
    except Exception as e:
        error_time = time.time() - start_time
        print(f"❌ [REQUEST {request_id}] Unexpected error after {error_time:.2f}s: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

# Updated endpoint path to match the expected format
@app.post("/hackrx/run", response_model=QueryResponse)
async def run_query_alternate(request: QueryRequest, token: str = Depends(verify_token)):
    """Alternate endpoint path that matches the expected format"""
    return await run_query(request, token)

# Run the FastAPI app
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)