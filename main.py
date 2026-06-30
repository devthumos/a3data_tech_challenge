import logging
import streamlit as st
import polars as pl
from dotenv import load_dotenv

from views.author import render_author_view
from views.genre import render_genre_view
from views.macro import render_macro_view
from rag_engine import EditorialRAGEngine

load_dotenv()

st.set_page_config(page_title="Plataforma Editorial Inteligente", layout="wide")


@st.cache_data(show_spinner=False)
def load_data(file_path: str) -> pl.DataFrame:
    """Loads and caches the primary dataset.

    Args:
        file_path: Path to the Parquet file.

    Returns:
        A Polars DataFrame containing the application data.
    """
    return pl.read_parquet(file_path)


@st.cache_resource(show_spinner=False)
def load_rag_engine() -> EditorialRAGEngine:
    """Instantiates and caches the RAG engine globally."""
    return EditorialRAGEngine()


def main() -> None:
    """Main application entry point."""
    st.title("📚 Plataforma Editorial de IA & Analytics")
    
    try:
        df_poc = load_data("./data/df_poc_dev_sample.parquet")
    except Exception as e:
        st.error(f"Critical error loading dataset: {e}")
        st.stop()
        
    try:
        engine = load_rag_engine()
    except Exception as e:
        st.error(f"Critical error instantiating RAG Engine: {e}")
        st.stop()

    view_selection = st.sidebar.radio(
        "Selecione o Foco da Análise:", 
        ["✍️ Performance de Autores", "📈 Tendências de Gêneros", "🌐 Visão Macro & Mercado"]
    )
    
    if view_selection == "✍️ Performance de Autores":
        render_author_view(df_poc, engine)
    elif view_selection == "📈 Tendências de Gêneros":
        render_genre_view(df_poc)
    elif view_selection == "🌐 Visão Macro & Mercado":
        render_macro_view(df_poc)


if __name__ == "__main__":
    main()