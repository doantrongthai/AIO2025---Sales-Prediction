import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OrdinalEncoder,
    OneHotEncoder,
    StandardScaler,
    MinMaxScaler,
    PolynomialFeatures
)


class IQRClipper(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        q25 = np.percentile(X, 25, axis=0)
        q75 = np.percentile(X, 75, axis=0)
        iqr = q75 - q25
        self.lower_ = q25 - 1.5 * iqr
        self.upper_ = q75 + 1.5 * iqr
        return self

    def transform(self, X):
        return np.clip(X, self.lower_, self.upper_)


def get_numeric_transformer(variance_threshold=0):
    return Pipeline(steps=[
        ('variance_remover', VarianceThreshold(threshold=variance_threshold)),
        ('imputer', KNNImputer()),
        ('winsorization', IQRClipper()),
        ('scaler', StandardScaler())
    ])


def get_categorical_transformer():
    return Pipeline(steps=[
        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)),
        ('imputer', KNNImputer())
    ])


def get_preprocessor(num_features, cat_features, variance_threshold=0):
    return ColumnTransformer(transformers=[
        ('num_transformer', get_numeric_transformer(variance_threshold), num_features),
        ('cat_transformer', get_categorical_transformer(), cat_features)
    ])


def preprocess_with_onehot(train_df, test_df):
    num_cols = [col for col in train_df.columns if train_df[col].dtype in ["float64", "int64"]]
    cat_cols = [col for col in train_df.columns if train_df[col].dtype not in ["float64", "int64"]]

    train_df[cat_cols] = train_df[cat_cols].fillna("none")
    test_df[cat_cols] = test_df[cat_cols].fillna("none")

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    train_cat_encoded = encoder.fit_transform(train_df[cat_cols])
    test_cat_encoded = encoder.transform(test_df[cat_cols])

    encoded_cols = list(encoder.get_feature_names_out(cat_cols))

    train_cat_encoded_df = pd.DataFrame(
        train_cat_encoded,
        columns=encoded_cols,
        index=train_df.index
    )
    test_cat_encoded_df = pd.DataFrame(
        test_cat_encoded,
        columns=encoded_cols,
        index=test_df.index
    )

    imputer = SimpleImputer()
    train_num_imputed = imputer.fit_transform(train_df[num_cols])
    test_num_imputed = imputer.transform(test_df[num_cols])

    train_num_imputed_df = pd.DataFrame(
        train_num_imputed,
        columns=num_cols,
        index=train_df.index
    )
    test_num_imputed_df = pd.DataFrame(
        test_num_imputed,
        columns=num_cols,
        index=test_df.index
    )

    return (train_num_imputed_df, test_num_imputed_df,
            train_cat_encoded_df, test_cat_encoded_df,
            num_cols, encoded_cols)


def create_polynomial_features(train_num_df, test_num_df, degree=2, interaction_only=True):
    poly_features = PolynomialFeatures(
        degree=degree,
        interaction_only=interaction_only,
        include_bias=False
    )

    train_poly = poly_features.fit_transform(train_num_df)
    test_poly = poly_features.transform(test_num_df)

    scaler = MinMaxScaler()
    train_poly_scaled = scaler.fit_transform(train_poly)
    test_poly_scaled = scaler.transform(test_poly)

    return train_poly_scaled, test_poly_scaled, poly_features