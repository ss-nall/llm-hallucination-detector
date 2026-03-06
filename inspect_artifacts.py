import pickle

path = r"c:\Users\hp\Downloads\hallucination_detector\models\pipeline_artifacts.pkl"
print("Loading", path)
d = pickle.load(open(path, "rb"))
print("keys", d.keys())
print("has params", "classifier_params" in d)
print("params keys", list(d.get("classifier_params", {}).keys()))
