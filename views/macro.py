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

def render_macro_view(df: pl.DataFrame) -> None:
    """Renders the executive macro view of platform statistics.

    Args:
        df: Polars DataFrame containing the application data.
    """
    st.header("Visão Macro: Estatísticas Globais da Plataforma")
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total de Avaliações", f"{df.shape[0]:,}".replace(",", "."))
    c2.metric("Leitores Únicos", f"{df['User_id'].n_unique():,}".replace(",", "."))
    c3.metric("Obras Catalogadas", f"{df['Title'].n_unique():,}".replace(",", "."))
    c4.metric("Autores Mapeados", f"{df['authors'].n_unique():,}".replace(",", "."))
    
    st.markdown("---")
    
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.subheader("📚 Top 10 Gêneros Populares")
        df_top_cat = (
            df.filter(pl.col("categories").is_not_null())
            .group_by("categories")
            .agg([pl.len().alias("Vol"), pl.col("score").mean().round(2).alias("Nota")])
            .sort("Vol", descending=True).head(10).to_pandas()
        )
        fig_cat = px.bar(
            df_top_cat, x="Vol", y="categories", orientation='h', 
            color="Nota", color_continuous_scale="Blues"
        )
        fig_cat.update_layout(yaxis={'categoryorder':'total ascending'}, yaxis_title="")
        st.plotly_chart(fig_cat, use_container_width=True)
        
        st.subheader("🕵️ Top 10 Super Leitores")
        st.caption("Usuários com maior volume absoluto de avaliações.")
        df_top_users = (
            df.filter(pl.col("User_id").is_not_null())
            .group_by("User_id")
            .agg([pl.len().alias("Avaliações Feitas"), pl.col("score").mean().round(2).alias("Média Dada")])
            .sort("Avaliações Feitas", descending=True).head(10).to_pandas()
        )
        
        fig_top_users = px.bar(
            df_top_users, x="User_id", y="Avaliações Feitas", 
            text="Avaliações Feitas", template="plotly_white"
        )
        fig_top_users.update_traces(marker_color="#E67E22", textposition="outside")
        fig_top_users.update_layout(yaxis_title="Avaliações", xaxis_title="ID do Leitor")
        st.plotly_chart(fig_top_users, use_container_width=True)

    with col_right:
        st.subheader("✍️ Top 10 Autores Mapeados")
        df_top_authors = (
            df.filter(pl.col("authors").is_not_null())
            .group_by("authors")
            .agg([pl.len().alias("Vol"), pl.col("score").mean().round(2).alias("Nota")])
            .sort("Vol", descending=True).head(10).to_pandas()
        )
        fig_authors = px.bar(
            df_top_authors, x="Vol", y="authors", orientation='h', 
            color="Nota", color_continuous_scale="Purp"
        )
        fig_authors.update_layout(yaxis={'categoryorder':'total ascending'}, yaxis_title="")
        st.plotly_chart(fig_authors, use_container_width=True)

        st.subheader("🌎 Distribuição Global de Sentimento")
        df_global_score = df.group_by("score").len().sort("score").to_pandas()
        df_global_score["score"] = df_global_score["score"].astype(str)
        fig_gscore = px.pie(
            df_global_score, values="len", names="score", hole=0.4,
            color="score", color_discrete_map={
                "5.0": "#27AE60", "4.0": "#2ECC71", 
                "3.0": "#F1C40F", "2.0": "#E67E22", "1.0": "#E74C3C"
            }
        )
        fig_gscore.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_gscore, use_container_width=True)