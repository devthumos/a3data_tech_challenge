import logging
import pandas as pd
import plotly.express as px
import polars as pl
import streamlit as st

# Configuração de Logger e Constantes
logging.basicConfig(
    filename="../logs/rag_audit.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

def render_genre_view(df: pl.DataFrame) -> None:
    """Renders the genre market trends view.

    Args:
        df: Polars DataFrame containing the application data.
    """
    st.header("Raio-X de Performance por Gênero Literário")
    
    genre_list = df["categories"].drop_nulls().unique().to_list()
    selected_genre = st.selectbox("Selecione o Gênero para Análise:", sorted(genre_list))
    
    df_genre = df.filter(pl.col("categories") == selected_genre)
    
    metrics_gen = df_genre.select([
        pl.col("score").mean().round(2).alias("nota_media"),
        pl.len().alias("total_reviews"),
        pl.col("Title").n_unique().alias("qtd_livros"),
        pl.col("authors").n_unique().alias("qtd_autores")
    ]).to_pandas()
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nota Média do Gênero", f"⭐ {metrics_gen['nota_media'][0]}")
    c2.metric("Engajamento Total", f"💬 {metrics_gen['total_reviews'][0]}")
    c3.metric("Obras no Catálogo", f"📖 {metrics_gen['qtd_livros'][0]}")
    c4.metric("Autores Ativos", f"✍️ {metrics_gen['qtd_autores'][0]}")
    
    st.markdown("---")
    
    col_dist, col_fans = st.columns(2)
    with col_dist:
        st.subheader("🎯 Distribuição de Notas (Sentimento)")
        df_pie = df_genre.group_by("score").len().sort("score").to_pandas()
        df_pie["score"] = df_pie["score"].astype(str)
        
        fig_pie = px.pie(
            df_pie, values="len", names="score", hole=0.4,
            color="score", color_discrete_map={
                "5.0": "#27AE60", "4.0": "#2ECC71", 
                "3.0": "#F1C40F", "2.0": "#E67E22", "1.0": "#E74C3C"
            }
        )
        fig_pie.update_traces(textposition='inside', textinfo='percent+label')
        fig_pie.update_layout(showlegend=False)
        st.plotly_chart(fig_pie, use_container_width=True)
        
    with col_fans:
        st.subheader("🕵️ Top 10 Leitores (Super Fãs do Gênero)")
        st.caption("Alvos ideais para recrutamento de leitores beta deste nicho.")
        
        df_fans = (
            df_genre.filter(pl.col("User_id").is_not_null())
            .group_by("User_id")
            .agg([
                pl.len().alias("Avaliações Feitas"),
                pl.col("score").mean().round(2).alias("Média Dada")
            ])
            .sort("Avaliações Feitas", descending=True).head(10).to_pandas()
        )
        
        fig_fans = px.bar(
            df_fans, x="User_id", y="Avaliações Feitas", text="Avaliações Feitas",
            color="Média Dada", color_continuous_scale="Oranges", template="plotly_white"
        )
        fig_fans.update_layout(yaxis_title="Volume de Reviews", xaxis_title="ID do Leitor")
        st.plotly_chart(fig_fans, use_container_width=True)

    st.markdown("---")

    col_authors, col_ts = st.columns(2)
    
    with col_authors:
        st.subheader("🏆 Top 10 Autores do Gênero")
        df_top_autores = (
            df_genre.group_by("authors")
            .agg([
                pl.col("score").mean().round(2).alias("Nota"),
                pl.len().alias("Reviews")
            ])
            .sort("Reviews", descending=True)
            .head(10)
            .to_pandas()
        )
        
        fig_authors = px.bar(
            df_top_autores, x="Reviews", y="authors", orientation='h', 
            template="plotly_white", text="Nota", color="Nota", color_continuous_scale="Purp"
        )
        fig_authors.update_layout(yaxis={'categoryorder':'total ascending'}, yaxis_title="", xaxis_title="Volume de Avaliações")
        st.plotly_chart(fig_authors, use_container_width=True)

    with col_ts:
        st.subheader("📈 Engajamento Histórico")
        data_col = "reviewTime" if "reviewTime" in df.columns else "publishedDate"

        df_ts_gen = (
            df_genre
            .filter(pl.col(data_col).is_not_null())
            .with_columns([
                pl.col(data_col).cast(pl.String).str.slice(0, 10).alias("Data_String")
            ])
            .filter(pl.col("Data_String").str.len_chars() >= 4)
        )

        if df_ts_gen.shape[0] > 0:
            pdf_ts_gen = df_ts_gen.select([pl.col("Data_String").alias("Data"), pl.col("score").alias("Score")]).to_pandas()
            pdf_ts_gen["Data"] = pd.to_datetime(pdf_ts_gen["Data"], errors='coerce')
            pdf_ts_gen = pdf_ts_gen.dropna(subset=["Data"]).sort_values("Data")
            pdf_ts_gen["Data"] = pdf_ts_gen["Data"].dt.date
            
            for s in [1, 2, 3, 4, 5]:
                pdf_ts_gen[f"Score {s}"] = (pdf_ts_gen["Score"] == s).astype(int)
            pdf_ts_gen["Total Acumulado"] = 1
            
            pdf_cum_gen = pdf_ts_gen.groupby("Data")[["Total Acumulado", "Score 1", "Score 2", "Score 3", "Score 4", "Score 5"]].sum().cumsum().reset_index()
            pdf_melted_gen = pdf_cum_gen.melt(id_vars=["Data"], var_name="Métrica", value_name="Quantidade Acumulada")
            
            fig_ts_gen = px.line(
                pdf_melted_gen, x="Data", y="Quantidade Acumulada", color="Métrica",
                template="plotly_white", markers=True,  # 🎯 CORREÇÃO: MARKERS ATIVADOS AQUI!
                color_discrete_map={
                    "Total Acumulado": "#2E4053", "Score 5": "#27AE60", "Score 4": "#2ECC71",
                    "Score 3": "#F1C40F", "Score 2": "#E67E22", "Score 1": "#E74C3C"
                }
            )
            # 🎯 CORREÇÃO: Garantindo que o Plotly entenda o eixo X como Data
            fig_ts_gen.update_layout(xaxis_title="Linha do Tempo", yaxis_title="Reviews Acumulados", xaxis=dict(type='date'))
            st.plotly_chart(fig_ts_gen, use_container_width=True)
        else:
            st.warning("Dados temporais insuficientes para gerar o gráfico.")

    st.markdown("---")

    st.subheader(f"📖 Principais Obras de {selected_genre}")
    df_catalogo_gen = (
        df_genre
        .group_by("Title")
        .agg([
            pl.col("authors").first().alias("Autor"),
            pl.col("score").mean().round(2).alias("Nota"),
            pl.len().alias("Avaliações")
        ])
        .filter(pl.col("Avaliações") > 2) 
        .sort("Nota", descending=True)
        .head(15) 
    )

    for livro in df_catalogo_gen.iter_rows(named=True):
        st.markdown(f"**📚 {livro['Title']}** (Autor: {livro['Autor']}) | ⭐ {livro['Nota']} | 💬 {livro['Avaliações']} reviews")