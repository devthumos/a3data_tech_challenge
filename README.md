# 📚 Plataforma Editorial Inteligente: IA & Analytics

**Desafio Técnico - Cientista de Dados (NLP/LLM) - A3Data**

## 🎯 Visão Geral

Esta aplicação é uma Prova de Conceito (POC) ponta a ponta desenvolvida para resolver o gargalo de exploração de dados editoriais. O sistema substitui a leitura e extração manual de milhares de avaliações de livros por uma arquitetura híbrida de **Business Intelligence (BI)** e **Inteligência Artificial Generativa (RAG)**.

O objetivo é fornecer ao time de analistas uma ferramenta capaz de gerar dossiês executivos de autores, mapear tendências de gêneros literários e prospectar leitores qualificados para entrevistas qualitativas, reduzindo o tempo de análise de dias para segundos, com controle total de custos (FinOps).

---

## 🏗️ Arquitetura e Decisões de Engenharia

O projeto foi construído sob o paradigma de **Star Schema** (para dados determinísticos) e **Retrieval-Augmented Generation (RAG)** para busca semântica, priorizando performance, observabilidade e governança.

* **Motor Analítico (BI):** Desenvolvido inteiramente em `Polars` via processamento *Lazy*, garantindo alta performance no tratamento de volumetria que causaria gargalos em memória (OOM) no Pandas tradicional.
* **Mitigação de Viés Estatístico:** Foi aplicado o **Teste-T de Welch** na ingestão dos dados para comprovar a distorção causada por avaliadores reincidentes (super-fãs/haters), aplicando-se uma deduplicação temporal corretiva.
* **Limpeza Vetorial (Densidade):** Aplicação de um threshold heurístico (corte no P25 de densidade de caracteres) para garantir que o vetor semântico seja alimentado apenas por argumentos densos, reduzindo o ruído algorítmico.
* **Filtragem Estrita em RAG:** Contorno da limitação de *post-filtering* do motor FAISS nativo utilizando a técnica de **Oversampling** (`fetch_k=1000`). Os metadados (Autor e Score) são filtrados de forma estrita em memória C++ antes da injeção de contexto na LLM, eliminando o risco de alucinações.
* **Telemetria & FinOps:** Integração nativa de logs de auditoria (`rag_audit.log`) capturando a latência da requisição, consumo de tokens e custo fracionado (USD) por inferência via *LangChain Callbacks*.

---

## 🚀 Funcionalidades Principais

1. **Dossiê de Performance (Generativo):** Criação de relatórios estruturados de autores, segmentados nativamente em Críticas, Elogios e Opiniões Neutras para evitar "Lost in the Middle" e viés de maioria da LLM.
2. **Hub de Prospecção de Leitores:** Chat conversacional que responde dúvidas analíticas e retorna a listagem exata de `User_id` dos leitores (leads) para recrutamento beta.
3. **Visão Macro & Micro (Analytics):** Dashboards interativos de tendências de mercado, histórico de engajamento acumulado, distribuição de notas por gênero e identificação de "Super Leitores".
4. **HITL (Human-In-The-Loop):** Feedback assíncrono acoplado ao chat para auditoria de usabilidade e registro em Data Lake (simulado) para futuro cálculo de *Answer Relevance*.

---

## 🛠️ Pré-requisitos e Setup

O projeto foi totalmente encapsulado via **Docker**, garantindo isolamento de dependências e execução reprodutível em qualquer ambiente.

* [Docker](https://docs.docker.com/get-docker/) e [Docker Compose](https://docs.docker.com/compose/install/) instalados.
* Chave de API válida (OpenAI ou OpenRouter).

### Passo 1: Clonar o repositório

```bash
git clone https://github.com/devthumos/a3data_tech_challenge
cd a3data_tech_challenge

```

### Passo 2: Configurar Variáveis de Ambiente

Crie um arquivo `.env` na raiz do projeto contendo as credenciais da API de LLM. Você pode se basear no arquivo `.env.example` (se existir).

```env
API_KEY=sk-sua_api_key_aqui
BASE_URL=https://api.openai.com/v1  # Ou URL do OpenRouter/Proxy
LLM_MODEL_NAME=gpt-4o-mini
EMBEDDER_MODEL_NAME=text-embedding-3-small

```

### Passo 3: Subir a aplicação via Docker

Construa a imagem e suba o contêiner em modo *detached*:

```bash
docker-compose up -d --build

```

A aplicação estará disponível instantaneamente através do endereço: `http://localhost:8501`.

---

## 📂 Estrutura do Repositório

```text
.
├── data/                               # Artefatos Parquet higienizados (Dim e Facts)
├── faiss_index_poc/                    # Artefatos FAISS (Index)
├── logs/                               # Arquivo local persistente de logs e FinOps
│   ├── rag_audit.log                   # View: Performance de Autores e Dossiê
├── views/                              # Camada de Visualização Modular (Streamlit)
│   ├── author.py                       # View: Performance de Autores e Dossiê
│   ├── genre.py                        # View: Tendências e Prospecção por Gêneros
│   └── macro.py                        # View: Agregações Globais de Mercado
├── rag_engine.py                       # Motor Central de IA (LangChain, FAISS, OpenAi)
├── main.py                             # Entrypoint da Aplicação (Controller/Router)
├── Cleaning_and_EDA.py                 # Pipeline de Ingestão, Testes Estatísticos e Limpeza
├── build_faiss.py                      # Pipeline de Geração Vetorial e Batch Embedding
├── docker-compose.yml                  # Orquestração do Contêiner
├── Dockerfile                          # Definição do Ambiente
├── requirements.txt                    # Dependências mapeadas
├── .env.example                        # .env de exemplo
└── README.md                           # Documentação

```

---

## 🚧 Débito Técnico & Roadmap (Versão 2.0)

A fim de garantir a agilidade da entrega (POC), algumas simplificações foram feitas de forma consciente. Para a escala em produção, o roadmap contempla:

* **Re-Ranking Vetorial (Cross-Encoder):** Implementação de um modelo de reordenação semântica para refinar o recall em autores que possuam centenas de milhares de avaliações.
* **Desacoplamento Backend (Microserviço):** Migração da classe `EditorialRAGEngine` para uma **FastAPI** assíncrona isolada, com Streaming de Tokens (SSE) para reduzir a percepção de latência do usuário no frontend.
* **Normalização Estrita de Entidades (NLP):** Refinamento do processo de *ETL/ELT* para aplicar exploração relacional na coluna `authors` (que atualmente é tratada como string aglutinada) e padronização absoluta de pontuação e *casing*.
* **Migração de Vetor DB:** Substituição do FAISS (Memory-bound) por uma solução escalável nativa em disco com pré-filtragem forte (Ex: Milvus, Qdrant ou Pinecone).

---

**Autor:** Luís Fernando Ferreira Pereira Lopes

**Posição:** Cientista de Dados (NLP/LLM)

**Contato:** https://www.linkedin.com/in/devthumos/