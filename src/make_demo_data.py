"""Demo için küçük, stratified örnek veri kümesi üretir (demo_data/*.csv).

Tam deneyle aynı bölme kodunu kullanır, yalnızca daha küçüktür:
1.500 örnek (1.200 train + 300 val) ve orantılı küçültülmüş resmi test altkümesi (1.140).
"""
import os

import pandas as pd

from src.data import load_ag_news


def main(out_dir="demo_data", max_samples=1500):
    tr_x, tr_y, va_x, va_y, te_x, te_y = load_ag_news(max_samples=max_samples)
    os.makedirs(out_dir, exist_ok=True)
    for name, x, y in (("train", tr_x, tr_y), ("val", va_x, va_y), ("test", te_x, te_y)):
        pd.DataFrame({"text": list(x), "label": list(y)}).to_csv(
            os.path.join(out_dir, f"{name}.csv"), index=False)
        print(name, len(y))


if __name__ == "__main__":
    main()
