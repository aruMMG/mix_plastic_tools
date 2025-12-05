# =========================
# Models
# =========================
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

def build_model(model_name, X_train, y_train):
    """
    Return an initialized sklearn model (or Pipeline) based on model_name.

    model_name options:
        - plsr        : Partial Least Squares Regression
        - pcr         : Principal Component Regression (PCA + LinearRegression)
        - svr         : Support Vector Regression (RBF kernel)
        - ridge       : Ridge Regression
        - lasso       : Lasso Regression
        - rf          : Random Forest Regressor
        - gbrt        : Gradient Boosting Regressor
    """
    n_samples, n_features = X_train.shape

    if model_name == "plsr":
        # Limit number of components to be safe
        n_components = min(10, n_features, n_samples - 1)
        if n_components < 1:
            n_components = 1
        model = PLSRegression(n_components=n_components)

    elif model_name == "pcr":
        n_components = min(10, n_features, n_samples - 1)
        if n_components < 1:
            n_components = 1
        model = Pipeline([
            ("pca", PCA(n_components=n_components)),
            ("reg", LinearRegression())
        ])

    elif model_name == "svr":
        # You typically want scaled data for SVR – either use
        # --preprocess scale, or we could wrap a scaler here.
        model = SVR(kernel="rbf", C=10.0, epsilon=0.1)

    elif model_name == "ridge":
        model = Ridge(alpha=1.0, random_state=42)

    elif model_name == "lasso":
        model = Lasso(alpha=0.001, max_iter=10000, random_state=42)

    elif model_name == "rf":
        model = RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            random_state=42,
            n_jobs=-1
        )

    elif model_name == "gbrt":
        model = GradientBoostingRegressor(random_state=42)

    else:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            "Expected one of: plsr, pcr, svr, ridge, lasso, rf, gbrt."
        )

    return model

