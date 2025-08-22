import subprocess, sys, pathlib

def test_rag_mock():
    repo = pathlib.Path(__file__).parent.parent
    # ensure store exists by running ingest
    subprocess.check_call([sys.executable, str(repo / "ingest.py")])
    out = subprocess.check_output([sys.executable, str(repo / "app.py"), "--mock", "--query", "What is RAG?" ], text=True)
    assert "MOCK RAG" in out
