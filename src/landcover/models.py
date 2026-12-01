from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from collections import Counter 
from imblearn.under_sampling import RandomUnderSampler 
from imblearn.over_sampling import SMOTE 
from imblearn.pipeline import Pipeline as ImbPipeline 

def make_rf():
    return RandomForestClassifier(
        n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=42
    )


def make_knn(n_neighbors=15):
    #KNN needs scaled features 
    return make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=n_neighbors, weights="distance",n_jobs=-1)
    )

def make_knn_pca(n_neighbors=15, n_components=8):
    return make_pipeline(
        StandardScaler(),
        PCA(n_components=n_components),
        KNeighborsClassifier(n_neighbors=n_neighbors, weights="distance", n_jobs=-1),
    )

def under_sample(max_per_class): 
    """Undersample: no class keep more than max_per_class pixels """
    def strategy(y):
        return {c: min(n, max_per_class) for c, n in Counter(y).items()}
    return strategy

def over_sample(min_per_class):
    """Oversample: no class has fewer than min_per_class pixels."""
    def strategy(y):
        return {c: max(n, min_per_class) for c, n in Counter(y).items()}
    return strategy

def make_rf_smote(max_per_class=50_000, min_per_class=20_000, k_neighbors=5):
    return ImbPipeline([
        ("under", RandomUnderSampler(sampling_strategy=under_sample(max_per_class), random_state=42)),
        ("smote", SMOTE(sampling_strategy=over_sample(min_per_class),
                        k_neighbors=k_neighbors, random_state=42)),
        # class_weight=None: the data is already balanced, don't correct twice
        ("clf", RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)),
    ])


