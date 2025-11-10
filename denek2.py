# yapay_zeka_robot_v3_turkce.py
# Tüm bileşenler Türkçe dil desteği ile güncellendi
# Online öğrenme özelliği eklendi

import flask
from flask import Flask, request, jsonify
import transformers
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    AutoModelForSeq2SeqLM,
    pipeline,
    GPT2LMHeadModel
)
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import redis
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.models import Word2Vec
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re
import json
import torch
from typing import List, Dict, Any
import logging
import datetime

# NLTK Türkçe verilerini indir
try:
    nltk.download('punkt')
    nltk.download('stopwords')
except:
    pass

# Türkçe stop words
TURKISH_STOP_WORDS = set([
    "acaba", "ama", "aslında", "az", "bazı", "belki", "biri", "birkaç",
    "birşey", "biz", "bu", "çok", "da", "daha", "de", "defa", "diye",
    "eğer", "en", "gibi", "hem", "hep", "hepsi", "her", "hiç", "için",
    "ile", "ise", "kez", "ki", "kim", "mı", "mu", "mü", "nasıl", "ne",
    "neden", "nerde", "nerede", "nereye", "niçin", "niye", "o", "sanki",
    "şey", "siz", "şu", "tüm", "ve", "veya", "ya", "yani", "ile", "bir",
    "bu", "şu", "o", "ve", "veya", "ama", "fakat", "ancak", "çünkü",
    "eğer", "ise", "de", "da", "ki", "mi", "mı", "mu", "mü", "dahi",
    "gibi", "kadar", "için", "göre", "karşı", "rağmen", "doğru", "sonra",
    "kendi", "hep", "her", "hiç", "bazı", "birçok", "birkaç", "çoğu",
    "az", "çok", "daha", "en", "pek", "sadece", "yalnız", "ancak", "acaba"
])

class TurkishTextPreprocessor:
    """Türkçe metin ön işleme sınıfı"""
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Türkçe metni temizle"""
        if not isinstance(text, str):
            return ""
        
        # Küçük harfe çevir
        text = text.lower()
        
        # Türkçe karakterleri koru, diğer karakterleri kaldır
        text = re.sub(r'[^a-z0-9ğüşıöç\s\.\?\!,]', '', text)
        
        # Fazla boşlukları temizle
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    @staticmethod
    def tokenize_turkish(text: str) -> List[str]:
        """Türkçe metni tokenlara ayır"""
        text = TurkishTextPreprocessor.clean_text(text)
        tokens = word_tokenize(text)
        
        # Stop words'leri filtrele
        tokens = [token for token in tokens if token not in TURKISH_STOP_WORDS]
        
        return tokens

class TurkishLanguageModel:
    """Türkçe dil modeli sınıfı"""
    
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.load_model()
    
    def load_model(self):
        """Türkçe GPT modelini yükle"""
        try:
            model_name = "redrussianarmy/gpt2-turkish"
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(model_name)
            
            # Pad token ekle
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                
            print("Türkçe GPT modeli başarıyla yüklendi")
            
        except Exception as e:
            print(f"Türkçe model yüklenemedi: {e}")
            self.load_fallback_model()
    
    def load_fallback_model(self):
        """Yedek model yükle"""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained("gpt2")
            self.model = AutoModelForCausalLM.from_pretrained("gpt2")
            self.tokenizer.add_special_tokens({
                'additional_special_tokens': ['ğ', 'ü', 'ş', 'ı', 'ö', 'ç', 'Ğ', 'Ü', 'Ş', 'İ', 'Ö', 'Ç']
            })
            print("Fallback İngilizce modeli yüklendi (Türkçe karakter desteği ile)")
        except Exception as e:
            print(f"Fallback model de yüklenemedi: {e}")
    
    def generate_turkish_response(self, prompt: str, max_length: int = 150) -> str:
        """Türkçe yanıt oluştur"""
        if not self.model or not self.tokenizer:
            return "Model yüklenemedi. Lütfen model dosyalarını kontrol edin."
        
        try:
            # Türkçe prompt hazırla
            turkish_prompt = f"Kullanıcı: {prompt}\nAsistan:"
            
            # Tokenize et
            inputs = self.tokenizer.encode(turkish_prompt, return_tensors='pt')
            
            # Model ile yanıt oluştur
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_length=len(inputs[0]) + max_length,
                    num_return_sequences=1,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1
                )
            
            # Yanıtı decode et
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Sadece asistan yanıtını al
            if "Asistan:" in response:
                response = response.split("Asistan:")[-1].strip()
            
            return response
            
        except Exception as e:
            return f"Yanıt oluşturulurken hata: {str(e)}"

class TurkishEmbeddingModel:
    """Türkçe embedding modeli"""
    
    def __init__(self):
        self.model = None
        self.load_model()
    
    def load_model(self):
        """Türkçe embedding modelini yükle"""
        try:
            # Çok dilli model kullan (Türkçe dahil)
            self.model = SentenceTransformer('sentence-transformers/distiluse-base-multilingual-cased-v2')
            print("Türkçe embedding modeli başarıyla yüklendi")
        except Exception as e:
            print(f"Embedding model yüklenemedi: {e}")
    
    def get_embedding(self, text: str):
        """Metin için embedding oluştur"""
        if self.model:
            return self.model.encode([text])[0]
        return None

class TurkishQAModel:
    """Türkçe Soru-Cevap modeli"""
    
    def __init__(self):
        self.qa_pipeline = None
        self.load_model()
    
    def load_model(self):
        """Türkçe QA modelini yükle"""
        try:
            self.qa_pipeline = pipeline(
                "question-answering",
                model="lserinol/bert-turkish-question-answering",
                tokenizer="lserinol/bert-turkish-question-answering"
            )
            print("Türkçe QA modeli başarıyla yüklendi")
        except Exception as e:
            print(f"Türkçe QA modeli yüklenemedi: {e}")
            # Fallback olarak İngilizce model
            try:
                self.qa_pipeline = pipeline("question-answering")
                print("İngilizce QA modeli yüklendi (fallback)")
            except Exception as e2:
                print(f"Fallback QA modeli de yüklenemedi: {e2}")
    
    def answer_question(self, question: str, context: str) -> Dict[str, Any]:
        """Soruyu cevapla"""
        if not self.qa_pipeline:
            return {"answer": "QA modeli yüklenemedi", "score": 0.0}
        
        try:
            result = self.qa_pipeline(question=question, context=context)
            return result
        except Exception as e:
            return {"answer": f"Hata: {str(e)}", "score": 0.0}

class TurkishSummarizer:
    """Türkçe özetleme modeli"""
    
    def __init__(self):
        self.summarizer = None
        self.load_model()
    
    def load_model(self):
        """Türkçe özetleme modelini yükle"""
        try:
            self.summarizer = pipeline(
                "summarization",
                model="microsoft/xtremedistil-l6-h256-uncased",  # Çok dilli model
                tokenizer="microsoft/xtremedistil-l6-h256-uncased"
            )
            print("Türkçe özetleme modeli başarıyla yüklendi")
        except Exception as e:
            print(f"Özetleme modeli yüklenemedi: {e}")
    
    def summarize_text(self, text: str, max_length: int = 150, min_length: int = 30) -> str:
        """Metni özetle"""
        if not self.summarizer:
            return "Özetleme modeli yüklenemedi"
        
        try:
            # Metni parçalara böl (model sınırlamaları için)
            chunks = self._split_text(text)
            summaries = []
            
            for chunk in chunks:
                summary = self.summarizer(
                    chunk,
                    max_length=max_length,
                    min_length=min_length,
                    do_sample=False
                )
                summaries.append(summary[0]['summary_text'])
            
            return " ".join(summaries)
        except Exception as e:
            return f"Özetleme hatası: {str(e)}"
    
    def _split_text(self, text: str, chunk_size: int = 500) -> List[str]:
        """Metni parçalara böl"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i:i + chunk_size])
            chunks.append(chunk)
        
        return chunks

class TurkishSentimentAnalyzer:
    """Türkçe duygu analizi"""
    
    def __init__(self):
        self.classifier = None
        self.load_model()
    
    def load_model(self):
        """Türkçe duygu analizi modelini yükle"""
        try:
            self.classifier = pipeline(
                "sentiment-analysis",
                model="sburkankurt/turkish-sentiment-analysis",
                tokenizer="sburkankurt/turkish-sentiment-analysis"
            )
            print("Türkçe duygu analizi modeli başarıyla yüklendi")
        except Exception as e:
            print(f"Duygu analizi modeli yüklenemedi: {e}")
    
    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """Metnin duygusunu analiz et"""
        if not self.classifier:
            return {"label": "NÖTR", "score": 0.5}
        
        try:
            result = self.classifier(text)[0]
            # Türkçe etiketlere çevir
            label_map = {
                "positive": "POZİTİF",
                "negative": "NEGATİF", 
                "neutral": "NÖTR"
            }
            result["label"] = label_map.get(result["label"], result["label"])
            return result
        except Exception as e:
            return {"label": "NÖTR", "score": 0.5, "error": str(e)}

class TurkishKnowledgeBase:
    """Türkçe bilgi tabanı - Online öğrenme özellikli"""
    
    def __init__(self):
        self.documents = []
        self.embeddings = []
        self.index = None
        self.embedding_model = TurkishEmbeddingModel()
        self.preprocessor = TurkishTextPreprocessor()
        self.learning_enabled = True
        self.min_similarity_threshold = 0.7  # Benzerlik eşiği
        self.max_documents = 1000  # Maksimum belge sayısı
        
        # Öğrenme geçmişi
        self.learning_history = []
    
    def add_document(self, document: str, source: str = "user_input"):
        """Bilgi tabanına belge ekle"""
        if not self.learning_enabled:
            return
            
        cleaned_doc = self.preprocessor.clean_text(document)
        
        # Çok kısa belgeleri ekleme
        if len(cleaned_doc.split()) < 3:
            return
            
        # Benzersizlik kontrolü
        if not self._is_duplicate(cleaned_doc):
            self.documents.append(cleaned_doc)
            
            # Embedding oluştur
            embedding = self.embedding_model.get_embedding(cleaned_doc)
            if embedding is not None:
                self.embeddings.append(embedding)
                
            # Öğrenme geçmişine ekle
            self.learning_history.append({
                "timestamp": datetime.datetime.now().isoformat(),
                "document": cleaned_doc,
                "source": source
            })
            
            print(f"📚 Yeni bilgi eklendi: {cleaned_doc[:50]}...")
    
    def _is_duplicate(self, document: str, similarity_threshold: float = 0.9) -> bool:
        """Yinelenen belge kontrolü"""
        if not self.documents or not self.index:
            return False
            
        try:
            doc_embedding = self.embedding_model.get_embedding(document)
            if doc_embedding is None:
                return False
                
            doc_embedding = np.array([doc_embedding]).astype('float32')
            distances, indices = self.index.search(doc_embedding, 1)
            
            if len(distances) > 0 and distances[0][0] < (1 - similarity_threshold):
                return True
        except Exception as e:
            print(f"Yinelenen kontrol hatası: {e}")
            
        return False
    
    def build_index(self):
        """FAISS indeksini oluştur veya güncelle"""
        if not self.embeddings:
            print("Embedding bulunamadı")
            return
        
        embeddings_array = np.array(self.embeddings).astype('float32')
        
        if self.index is None:
            # Yeni indeks oluştur
            self.index = faiss.IndexFlatL2(embeddings_array.shape[1])
        else:
            # Mevcut indeksi temizle
            self.index.reset()
            
        self.index.add(embeddings_array)
        print(f"✅ FAISS indeksi güncellendi ({len(self.documents)} belge)")
    
    def search(self, query: str, k: int = 3) -> List[str]:
        """Benzer belgeleri ara"""
        if self.index is None or not self.documents:
            return []
        
        query_embedding = self.embedding_model.get_embedding(query)
        if query_embedding is None:
            return []
        
        query_embedding = np.array([query_embedding]).astype('float32')
        distances, indices = self.index.search(query_embedding, k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.documents):
                # Benzerlik skoruna göre filtrele
                similarity = 1 - distances[0][i]  # L2 distance'ı similarity'ye çevir
                if similarity > self.min_similarity_threshold:
                    results.append(self.documents[idx])
        
        return results
    
    def enable_learning(self):
        """Online öğrenmeyi etkinleştir"""
        self.learning_enabled = True
        print("✅ Online öğrenme etkinleştirildi")
    
    def disable_learning(self):
        """Online öğrenmeyi devre dışı bırak"""
        self.learning_enabled = False
        print("⏸️ Online öğrenme devre dışı bırakıldı")
    
    def get_learning_stats(self) -> Dict[str, Any]:
        """Öğrenme istatistiklerini getir"""
        return {
            "total_documents": len(self.documents),
            "learning_enabled": self.learning_enabled,
            "recent_learnings": self.learning_history[-10:] if self.learning_history else []
        }
    
    def learn_from_conversation(self, user_input: str, bot_response: str):
        """Konuşmadan öğren"""
        if not self.learning_enabled:
            return
            
        # Kullanıcı girdisini bilgi olarak ekle (anlamlıysa)
        if self._is_meaningful_knowledge(user_input):
            self.add_document(user_input, "user_question")
        
        # Bot yanıtını bilgi olarak ekle (anlamlıysa)
        if self._is_meaningful_knowledge(bot_response):
            self.add_document(bot_response, "bot_response")
            
        # İndeksi periyodik olarak güncelle
        if len(self.documents) % 5 == 0:  # Her 5 yeni bilgide bir güncelle
            self.build_index()
    
    def _is_meaningful_knowledge(self, text: str) -> bool:
        """Metnin anlamlı bilgi içerip içermediğini kontrol et"""
        # Çok kısa metinleri elene
        words = text.split()
        if len(words) < 4:
            return False
            
        # Soru cümlelerini ele (genellikle "mi, mı, mu, mü" ile biten)
        question_indicators = ["mi?", "mı?", "mu?", "mü?", "mi", "mı", "mu", "mü"]
        if any(text.endswith(indicator) for indicator in question_indicators):
            return False
            
        # Anlamsız kalıpları kontrol et
        meaningless_patterns = ["merhaba", "teşekkür", "güle güle", "hoşça kal"]
        if any(pattern in text.lower() for pattern in meaningless_patterns):
            return False
            
        return True

class TurkishChatBot:
    """Türkçe chatbot sınıfı - Online öğrenme özellikli"""
    
    def __init__(self):
        self.language_model = TurkishLanguageModel()
        self.qa_model = TurkishQAModel()
        self.summarizer = TurkishSummarizer()
        self.sentiment_analyzer = TurkishSentimentAnalyzer()
        self.knowledge_base = TurkishKnowledgeBase()
        self.conversation_history = []
        
        # Örnek bilgiler ekle
        self._initialize_knowledge_base()
    
    def _initialize_knowledge_base(self):
        """Bilgi tabanını örnek verilerle başlat"""
        sample_knowledge = [
            "Türkiye'nin başkenti Ankara'dır.",
            "İstanbul Türkiye'nin en kalabalık şehridir.",
            "Türkçe Latin alfabesi kullanır.",
            "Türkiye'de resmi dil Türkçedir.",
            "Türk lirası Türkiye'nin resmi para birimidir.",
            "Türkiye Asya ve Avrupa kıtaları arasında köprü görevi görür.",
            "Türkiye'de dört mevsim yaşanır: ilkbahar, yaz, sonbahar, kış.",
            "Türk kahvesi UNESCO tarafından kültürel miras olarak kabul edilmiştir.",
            "Türkiye cumhuriyet ile yönetilmektedir.",
            "Türk bayrağı kırmızı zemin üzerinde beyaz ay ve yıldızdan oluşur."
        ]
        
        for knowledge in sample_knowledge:
            self.knowledge_base.add_document(knowledge, "initial_knowledge")
        
        self.knowledge_base.build_index()
    
    def chat(self, user_input: str) -> str:
        """Kullanıcı girişine yanıt ver ve öğren"""
        # Girdiyi temizle
        cleaned_input = TurkishTextPreprocessor.clean_text(user_input)
        
        # Konuşma geçmişine ekle
        self.conversation_history.append(f"Kullanıcı: {user_input}")
        
        # Bilgi tabanında ara
        relevant_info = self.knowledge_base.search(cleaned_input)
        context = " ".join(relevant_info)
        
        # Duygu analizi
        sentiment = self.sentiment_analyzer.analyze_sentiment(user_input)
        
        # QA modeli ile cevap ara
        if context:
            qa_result = self.qa_model.answer_question(cleaned_input, context)
            if qa_result["score"] > 0.3:  # Eşik değeri
                response = qa_result["answer"]
            else:
                # Language model ile yanıt oluştur
                enhanced_prompt = f"Bağlam: {context}\nSoru: {user_input}\nYanıt:"
                response = self.language_model.generate_turkish_response(enhanced_prompt)
        else:
            # Direkt language model ile yanıt oluştur
            response = self.language_model.generate_turkish_response(user_input)
        
        # ONLINE ÖĞRENME: Konuşmadan öğren
        self.knowledge_base.learn_from_conversation(user_input, response)
        
        # Konuşma geçmişine yanıtı ekle
        self.conversation_history.append(f"Asistan: {response}")
        
        # Geçmişi sınırla
        if len(self.conversation_history) > 10:
            self.conversation_history = self.conversation_history[-10:]
        
        return response
    
    def summarize_conversation(self) -> str:
        """Konuşma geçmişini özetle"""
        conversation_text = " ".join(self.conversation_history)
        return self.summarizer.summarize_text(conversation_text)
    
    def get_learning_status(self) -> Dict[str, Any]:
        """Öğrenme durumunu getir"""
        return self.knowledge_base.get_learning_stats()
    
    def toggle_learning(self, enable: bool = None):
        """Öğrenmeyi aç/kapat"""
        if enable is None:
            enable = not self.knowledge_base.learning_enabled
            
        if enable:
            self.knowledge_base.enable_learning()
        else:
            self.knowledge_base.disable_learning()
        
        return self.knowledge_base.learning_enabled

# Flask uygulaması
app = Flask(__name__)
chatbot = TurkishChatBot()

@app.route('/chat', methods=['POST'])
def chat_endpoint():
    """Chat endpoint"""
    try:
        data = request.get_json()
        user_message = data.get('message', '')
        
        if not user_message:
            return jsonify({"error": "Mesaj boş olamaz"}), 400
        
        response = chatbot.chat(user_message)
        
        return jsonify({
            "response": response,
            "status": "success"
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/summarize', methods=['POST'])
def summarize_endpoint():
    """Özetleme endpoint"""
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({"error": "Metin boş olamaz"}), 400
        
        summary = chatbot.summarizer.summarize_text(text)
        
        return jsonify({
            "summary": summary,
            "status": "success"
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/sentiment', methods=['POST'])
def sentiment_endpoint():
    """Duygu analizi endpoint"""
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({"error": "Metin boş olamaz"}), 400
        
        sentiment = chatbot.sentiment_analyzer.analyze_sentiment(text)
        
        return jsonify({
            "sentiment": sentiment,
            "status": "success"
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/learning/status', methods=['GET'])
def learning_status_endpoint():
    """Öğrenme durumu endpoint"""
    try:
        stats = chatbot.get_learning_status()
        return jsonify({
            "learning_stats": stats,
            "status": "success"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/learning/toggle', methods=['POST'])
def toggle_learning_endpoint():
    """Öğrenmeyi aç/kapat endpoint"""
    try:
        data = request.get_json()
        enable = data.get('enable', None)
        
        new_status = chatbot.toggle_learning(enable)
        
        return jsonify({
            "learning_enabled": new_status,
            "status": "success"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Sağlık kontrolü"""
    return jsonify({"status": "healthy", "language": "turkish"})

# Komut satırı arayüzü
def main():
    """Ana fonksiyon"""
    print("🤖 Türkçe Yapay Zeka Robotu v3.0 - Online Öğrenme")
    print("=" * 50)
    print("Komutlar:")
    print("- 'çıkış' veya 'exit': Programdan çık")
    print("- 'özetle': Konuşma geçmişini özetle")
    print("- 'temizle': Konuşma geçmişini temizle")
    print("- 'öğrenme': Öğrenme durumunu göster")
    print("- 'öğrenme aç': Online öğrenmeyi aç")
    print("- 'öğrenme kapat': Online öğrenmeyi kapat")
    print("=" * 50)
    
    while True:
        try:
            user_input = input("\n👤 Sen: ").strip()
            
            if user_input.lower() in ['çıkış', 'exit', 'quit']:
                print("👋 Görüşmek üzere!")
                break
            
            elif user_input.lower() == 'özetle':
                summary = chatbot.summarize_conversation()
                print(f"\n📝 Konuşma Özeti: {summary}")
                continue
            
            elif user_input.lower() == 'temizle':
                chatbot.conversation_history = []
                print("🗑️ Konuşma geçmişi temizlendi")
                continue
                
            elif user_input.lower() == 'öğrenme':
                stats = chatbot.get_learning_status()
                print(f"\n📊 Öğrenme Durumu:")
                print(f"   Toplam belge: {stats['total_documents']}")
                print(f"   Öğrenme aktif: {stats['learning_enabled']}")
                if stats['recent_learnings']:
                    print(f"   Son öğrenmeler:")
                    for item in stats['recent_learnings'][-3:]:
                        print(f"   - {item['document'][:50]}...")
                continue
                
            elif user_input.lower() == 'öğrenme aç':
                chatbot.toggle_learning(True)
                print("✅ Online öğrenme etkinleştirildi")
                continue
                
            elif user_input.lower() == 'öğrenme kapat':
                chatbot.toggle_learning(False)
                print("⏸️ Online öğrenme devre dışı bırakıldı")
                continue
            
            # Yanıt oluştur
            response = chatbot.chat(user_input)
            print(f"🤖 Robot: {response}")
            
        except KeyboardInterrupt:
            print("\n👋 Görüşmek üzere!")
            break
        except Exception as e:
            print(f"❌ Hata: {str(e)}")

if __name__ == "__main__":
    # Flask sunucusunu başlat
    print("Türkçe Yapay Zeka Robotu başlatılıyor...")
    
    # Komut satırı arayüzünü başlat
    main()
