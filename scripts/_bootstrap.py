"""Permite rodar os scripts sem `pip install -e .` (adiciona src/ ao path)."""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# imprime cada linha na hora (útil quando a saída vai para arquivo/log durante treinos longos)
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:  # noqa: BLE001
    pass
