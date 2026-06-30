import logging
import pandas as pd
import plotly.express as px
import polars as pl
import streamlit as st

from rag_engine import EditorialRAGEngine

# Configuração de Logger e Constantes
logging.basicConfig(
    filename="../logs/rag_audit.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)


def render_author_view(df: pl.DataFrame, rag: EditorialRAGEngine) -> None:
    """Renders the author performance and RAG analysis view.

    Args:
        df: Polars DataFrame containing the application data.
        rag: Initialized EditorialRAGEngine instance.
    """
    st.header("Raio-X de Performance do Autor & Catálogo")
    
    authors_list = df["authors"].drop_nulls().unique().to_list()
    selected_author = st.selectbox("Selecione o Autor para Análise:", sorted(authors_list))
    
    df_author = df.filter(pl.col("authors") == selected_author)
    
    metrics_df = df_author.select([
        pl.col("score").mean().round(2).alias("nota_media"),
        pl.len().alias("total_reviews"),
        pl.col("Title").n_unique().alias("qtd_livros"),
        (pl.col("score").max() - pl.col("score").min()).alias("oscilacao_nota")
    ]).to_pandas()
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nota Média Orgânica", f"⭐ {metrics_df['nota_media'][0]}")
    c2.metric("Volume de Críticas", f"💬 {metrics_df['total_reviews'][0]}")
    c3.metric("Obras no Catálogo", f"📖 {metrics_df['qtd_livros'][0]}")
    c4.metric("Índice de Oscilação", f"📉 {metrics_df['oscilacao_nota'][0]}")
    
    st.markdown("---")
    
    c_dist, c_books = st.columns(2)
    with c_dist:
        st.subheader("🎯 Histórico de Notas (Frequência Absoluta)")
        df_dist = df_author.group_by("score").len().sort("score").to_pandas()
        df_dist["score"] = df_dist["score"].astype(str)
        fig_dist = px.bar(df_dist, x="score", y="len", template="plotly_white", text="len")
        fig_dist.update_traces(marker_color="#4682B4", textposition="outside")
        fig_dist.update_layout(yaxis_title="Votos", xaxis_title="Score")
        st.plotly_chart(fig_dist, use_container_width=True)
        
    with c_books:
        st.subheader("📊 Notas Médias por Livro")
        df_books = (
            df_author.group_by("Title")
            .agg([pl.col("score").mean().round(2).alias("Nota Média"), pl.len().alias("Reviews")])
            .sort("Nota Média", descending=True).to_pandas()
        )
        df_books["Label_Exibicao"] = df_books.apply(lambda r: f"{r['Nota Média']} ({r['Reviews']} revs)", axis=1)
        fig_books = px.bar(df_books, x="Title", y="Nota Média", template="plotly_white", text="Label_Exibicao")
        fig_books.update_traces(marker_color="#20B2AA", textposition="outside")
        fig_books.update_layout(yaxis_title="Nota Média", xaxis_title="")
        st.plotly_chart(fig_books, use_container_width=True)

    st.markdown("---")

    st.subheader("📈 Linha do Tempo: Acúmulo de Engajamento e Sentimento")
    st.markdown("Este gráfico rastreia a velocidade e o acúmulo histórico de avaliações separadas por faixas de score.")

    data_col = "reviewTime" if "reviewTime" in df.columns else "publishedDate"

    df_ts_base = (
        df_author
        .filter(pl.col(data_col).is_not_null())
        .with_columns([
            pl.col(data_col).cast(pl.String).str.slice(0, 10).alias("Data_String")
        ])
        .filter(pl.col("Data_String").str.len_chars() >= 4)
    )

    if df_ts_base.shape[0] > 0:
        pdf_ts = df_ts_base.select([
            pl.col("Data_String").alias("Data"),
            pl.col("score").alias("Score")
        ]).to_pandas()
        
        pdf_ts["Data"] = pd.to_datetime(pdf_ts["Data"], errors='coerce')
        pdf_ts = pdf_ts.dropna(subset=["Data"]).sort_values("Data")
        pdf_ts["Data"] = pdf_ts["Data"].dt.date
        
        for s in [1, 2, 3, 4, 5]:
            pdf_ts[f"Score {s}"] = (pdf_ts["Score"] == s).astype(int)
        pdf_ts["Total Acumulado"] = 1
        
        pdf_cum = pdf_ts.groupby("Data")[["Total Acumulado", "Score 1", "Score 2", "Score 3", "Score 4", "Score 5"]].sum().cumsum().reset_index()
        pdf_melted = pdf_cum.melt(id_vars=["Data"], var_name="Métrica", value_name="Quantidade Acumulada")
        
        with st.expander("🛠️ Console de Debug: Dados da Série Temporal", expanded=False):
            st.write(f"**Coluna de tempo utilizada:** `{data_col}`")
            st.write(f"**Quantidade de datas únicas processadas:** `{pdf_cum['Data'].nunique()}`")
            st.write("**Dataframe derretido (Melted) final:**")
            st.dataframe(pdf_melted)

        fig_ts = px.line(
            pdf_melted,
            x="Data",
            y="Quantidade Acumulada",
            color="Métrica",
            template="plotly_white",
            markers=True, 
            color_discrete_map={
                "Total Acumulado": "#2E4053",
                "Score 5": "#27AE60",
                "Score 4": "#2ECC71",
                "Score 3": "#F1C40F",
                "Score 2": "#E67E22",
                "Score 1": "#E74C3C"
            }
        )
        fig_ts.update_layout(xaxis_title="Linha do Tempo", yaxis_title="Volume Acumulado", xaxis=dict(type='date'))
        st.plotly_chart(fig_ts, use_container_width=True)
    else:
        st.warning("Dados temporais insuficientes ou inválidos para gerar o gráfico de acúmulo.")

    st.markdown("---")
    
    st.subheader("✨ Hub de Inteligência Editorial & Recrutamento")
    st.markdown("#### 📑 Síntese de Performance")
    
    if st.button(f"🧠 Gerar Dossiê de Estilo para {selected_author}"):
        with st.spinner("Sintetizando dossiê executivo..."):
            dossier_text, dossier_metrics = rag.gerar_dossie_autor(selected_author)
            st.info(f"**Dossiê Crítico: {selected_author}**")
            st.write(dossier_text)
            
            st.markdown("---")
            st.caption("⚙️ **Telemetria de Inferência (Production Metrics)**")
            m1, m2, m3 = st.columns(3)
            m1.metric("Latência", f"{dossier_metrics['latencia']}s")
            m2.metric("Tokens Usados", f"{dossier_metrics['tokens']}")
            m3.metric("Custo Estimado", f"${dossier_metrics['custo']:.5f}")

    st.markdown("#### 💬 Assistente de Investigação de Leitores")
    st.caption("Filtre as faixas de nota e faça perguntas direcionadas para prospectar perfis para entrevistas.")
    
    score_filters = st.multiselect(
        "Filtre o sentimento da busca (Scores):",
        options=[1, 2, 3, 4, 5],
        default=[1, 2, 3, 4, 5],
        help="Selecione quais notas a IA deve considerar no espaço vetorial antes de responder."
    )
    
    chat_query = st.chat_input(f"Ex: Quais as principais reclamações dos leitores sobre {selected_author}?")
    
    if chat_query:
        if not score_filters:
            st.warning("⚠️ Selecione pelo menos uma faixa de Score para realizar a prospecção.")
        else:
            with st.spinner("Mapeando clusters semânticos e identificando leitores..."):
                # Assegure-se de que os argumentos batem com a versão final refatorada do rag_engine.py
                resp_ia, user_cards, rag_metrics = rag.buscar_usuarios_relevantes(
                    query=chat_query, autor=selected_author, scores=score_filters
                )
                
                st.markdown(f"**🕵️ Análise da IA sobre a pergunta:** *'{chat_query}'*")
                st.write(resp_ia)
                
                st.markdown("---")
                st.caption("⚙️ **Telemetria de Inferência (Production Metrics)**")
                m1, m2, m3, m4, m5 = st.columns([1, 1, 1, 1.5, 1])
                m1.metric("Latência", f"{rag_metrics['latencia']}s")
                m2.metric("Tokens Usados", f"{rag_metrics['tokens']}")
                m3.metric("Custo Estimado", f"${rag_metrics['custo']:.5f}")
                
                with m4:
                    st.write("Avalie esta resposta:")
                    c_up, c_down = st.columns(2)
                    if c_up.button("👍 Útil", key=f"up_{selected_author}"):
                        logging.info(f"FEEDBACK POSITIVO | Autor: {selected_author} | Query: '{chat_query}'")
                        st.toast("Feedback positivo registrado no Audit Log!")
                    if c_down.button("👎 Ruim", key=f"down_{selected_author}"):
                        logging.warning(f"FEEDBACK NEGATIVO | Autor: {selected_author} | Query: '{chat_query}'")
                        st.toast("Feedback negativo registrado no Audit Log!")
                
                st.markdown("#### 🎯 Leitores Mapeados para Entrevista:")
                if user_cards:
                    for usr in user_cards:
                        with st.expander(f"👤 User_id: {usr['user_id']} | 📖 {usr['title']} | ⭐ Nota: {usr['score']}"):
                            st.write(f"*{usr['text']}*")
                else:
                    st.info("Nenhum review atingiu os critérios de relevância para esta combinação de autor, pergunta e scores.")

    st.subheader("📖 Inventário Detalhado do Catálogo")
    df_catalogo_livros = (
        df_author
        .group_by("Title")
        .agg([
            pl.col("score").mean().round(2).alias("Nota Média"),
            pl.len().alias("Avaliações"),
            pl.col("publishedDate").first().fill_null("N/A").alias("Lançamento"),
            pl.col("publisher").first().fill_null("Desconhecida").alias("Editora"),
            pl.col("description").first().fill_null("Sem sinopse disponível.").alias("Sinopse")
        ])
        .sort("Nota Média", descending=True)
    )

    for livro in df_catalogo_livros.iter_rows(named=True):
        with st.expander(f"📚 {livro['Title']}  |  ⭐ {livro['Nota Média']} ({livro['Avaliações']} reviews)"):
            c1, c2 = st.columns([1, 3])
            with c1:
                st.markdown(f"**📅 Lançamento:** {livro['Lançamento']}")
                st.markdown(f"**🏢 Editora:** {livro['Editora']}")
            with c2:
                st.markdown(f"**📝 Sinopse:**")
                st.write(livro['Sinopse'])