"""Smoke-test the shared feature engineering module."""
import sys, time
sys.path.insert(0, "/Users/skm/ai-manufacturing-efficiency")
from manufacturing_ai import features as F

t0 = time.time()
raw = F.load_dataset("/Users/skm/Downloads/Thales_Group_Manufacturing.csv")
df, X = F.prepare(raw)
print(f"load+prepare: {time.time()-t0:.1f}s")
print("raw:", raw.shape, "| engineered:", df.shape, "| matrix:", X.shape)
print("matrix NaNs:", int(X.isna().sum().sum()))
print("\nmatrix head:\n", X.head(3).T.head(40).round(3))
print("\nAny inf:", (~X.apply(lambda s: s.abs() < 1e12)).sum().sum())
print("\nFeature groups coverage:", len(F.FEATURE_GROUPS), "of", len(F.BASE_FEATURES))
missing = set(F.BASE_FEATURES) - set(F.FEATURE_GROUPS)
print("Ungrouped features:", missing)
