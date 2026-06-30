from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.callbacks.manager import get_openai_callback
from typing import Any, Dict, List, Tuple
import logging
import os
import time

# Configuração de Logger e Constantes
logging.basicConfig(
    filename="./logs/rag_audit.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

load_dotenv()

API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME")
EMBEDDER_MODEL_NAME = os.getenv("EMBEDDER_MODEL_NAME")


class EditorialRAGEngine:
    """Motor de busca semântica e síntese para análise editorial."""

    def __init__(self, index_path: str = "faiss_index_poc"):
        global API_KEY, BASE_URL, EMBEDDER_MODEL_NAME, LLM_MODEL_NAME

        self.embeddings = OpenAIEmbeddings(
            openai_api_key=API_KEY,
            openai_api_base=BASE_URL,
            model=EMBEDDER_MODEL_NAME
        )
        self.vector_store = FAISS.load_local(
            index_path, 
            self.embeddings, 
            allow_dangerous_deserialization=True
        )
        self.llm = ChatOpenAI(
            openai_api_key=API_KEY,
            openai_api_base=BASE_URL,
            model_name=LLM_MODEL_NAME,
            temperature=0.3
        )

    def _log_metrics(self, autor: str, action: str, cb: Any, duration: float, n_docs: int) -> None:
        """Centraliza o registro de telemetria e FinOps."""
        msg = (
            f"ACTION: {action} | Autor: {autor} | Latência: {duration:.2f}s | "
            f"Docs: {n_docs} | Tokens: {cb.total_tokens} | Custo: ${cb.total_cost:.6f}"
        )
        logging.info(msg)

    def gerar_dossie_autor(self, autor: str) -> Tuple[str, Dict[str, float]]:
        """Gera dossiê estratificado por sentimento com pré-filtragem."""
        start = time.time()
        
        # Estrutura de busca por sentimento
        search_configs = [
            {"label": "criticas", "query": f"falhas de {autor}", "scores": [1, 2]},
            {"label": "neutros", "query": f"ritmo de {autor}", "scores": [3]},
            {"label": "elogios", "query": f"qualidades de {autor}", "scores": [4, 5]}
        ]

        k_rag = 3
        n_docs = 0
        contexto = {}
        for config in search_configs:
            docs = []
            for s in config["scores"]:
                docs.extend(self.vector_store.similarity_search(
                    config["query"], k=k_rag, filter={"authors": autor, "score": s}, fetch_k=1000
                ))
            contexto[config["label"]] = "\n- ".join([d.page_content for d in docs]) if docs else "Sem dados."
            n_docs += len(docs)

        prompt = ChatPromptTemplate.from_template("""
        Você é um crítico literário sênior e analista editorial de uma grande corporação.
        Sua tarefa é gerar um Dossiê Executivo de Performance para o autor: {autor}.
        
        Abaixo estão os dados reais extraídos do nosso espaço vetorial, isolados nativamente por faixa de sentimento.
        Analise os três blocos friamente e sintetize o comportamento de mercado do autor.

        🔴 Críticas: {criticas}
        🟡 Neutros: {neutros}
        🟢 Elogios: {elogios}

        Com base nesses cenários, gere o relatório técnico final dividido estritamente em:
        1. Estilo e Assinatura de Escrita Predominante.
        2. Principais Alavancas de Sucesso (O que o público ama).
        3. Principais Riscos de Produto (Onde a narrativa falha ou cansa o leitor).
        4. Veredito de Viabilidade (Direcionamento estratégico para a editora).

        ⚠️ REGRA CRÍTICA: Baseie sua análise ESTritamente no contexto fornecido acima. 
        Se o contexto não contiver informações suficientes para um dos tópicos, declare explicitamente: 'Não há dados suficientes nas avaliações analisadas'.
        Não invente características, sinopses ou opiniões
        """)

        with get_openai_callback() as cb:
            chain = prompt | self.llm
            res = chain.invoke({"autor": autor, **contexto})
            metrics = {"latencia": round(time.time() - start, 2), "tokens": cb.total_tokens, "custo": cb.total_cost}
            self._log_metrics(autor, "DOSSIE", cb, metrics["latencia"], n_docs)
            
        return res.content, metrics

    def buscar_usuarios_relevantes(self, query: str, autor: str, scores: List[int]) -> Tuple[str, List[Dict], Dict]:
        """Busca usuários qualificados para recrutamento via RAG contextual."""
        start = time.time()
        scores = scores or [1, 2, 3, 4, 5]
        docs_filtrados = []
        
        for s in scores:
            docs = self.vector_store.similarity_search(
                f"{query} (Autor: {autor})", k=4, filter={"authors": autor, "score": s}, fetch_k=1000
            )
            docs_filtrados.extend(docs)

        contexto = "\n\n".join([f"[{d.metadata['User_id']}] (Nota {d.metadata['score']}): {d.page_content}" for d in docs_filtrados])
        prompt = ChatPromptTemplate.from_template("""
        Você é um assistente de inteligência editorial sênior. Seu objetivo é ajudar o analista a explorar as avaliações dos leitores.
        Você está conversando especificamente sobre o autor: {autor}.
        
        Responda à pergunta do analista de forma direta, analítica e estritamente baseada no contexto de avaliações fornecido abaixo.
        Sempre que identificar pontos críticos ou elogios fortes, mencione quais usuários (User_id) fizeram esses comentários para apoiar o recrutamento.
        Responda: {pergunta}.\nContexto: {contexto}""")
        
        with get_openai_callback() as cb:
            res = chain = prompt | self.llm
            resposta = chain.invoke({"autor": autor, "pergunta": query, "contexto": contexto or "Sem dados."})
            metrics = {"latencia": round(time.time() - start, 2), "tokens": cb.total_tokens, "custo": cb.total_cost}
            self._log_metrics(autor, "CHAT_PROSPEC", cb, metrics["latencia"], len(docs_filtrados))
            
        profiles = [{"user_id": d.metadata["User_id"], "title": d.metadata["Title"], "score": d.metadata["score"], "text": d.page_content} for d in docs_filtrados]
        
        return resposta.content, profiles, metrics