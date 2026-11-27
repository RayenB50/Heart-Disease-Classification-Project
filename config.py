from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
FIG = OUT / 'figures'
PROC = ROOT / 'data/processed'
for p in (OUT, FIG, PROC):
    p.mkdir(parents=True, exist_ok=True)
SEED = 42
GAP_LIMIT = 0.05
COLS = 'age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal num'.split()
NUM = 'age trestbps chol thalach oldpeak'.split()
CAT = 'sex cp fbs restecg exang slope thal'.split()

def save(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=160, bbox_inches='tight')
    plt.close()