"""python -m src.retrieval build   -> embed announcement summaries into data/vector/ (Vertex, ~Rs 5)."""
import sys

from src.config import Config
from src.retrieval.search import build_index

if __name__ == "__main__":
    if sys.argv[1:] != ["build"]:
        sys.exit(__doc__)
    build_index(Config.load())
