# Smart Land Price Prediction System

A Flask web app that serves predictions from a trained CatBoost regression
model (`land_price_prediction_model.cbm`). The form is **auto-generated at
startup** directly from the model's own `feature_names_` and
`get_cat_feature_indices()` — there is no hardcoded feature list anywhere
in the code, so if the model is retrained with different columns, the form
updates itself automatically.

## What it does

- Loads `model/land_price_prediction_model.cbm` with
  `CatBoostRegressor().load_model()` at startup.
- Reads `model.feature_names_` and `model.get_cat_feature_indices()` to
  build the form: text inputs for categorical features, number inputs for
  everything else. `Record_ID` is excluded (it's an identifier, not a
  predictor).
- On submit, builds a single-row `pandas.DataFrame` with columns in the
  exact order of `model.feature_names_`, casts each value to the right
  type, and calls `model.predict()`.
- Treats `Plot_Size_sqyd` as the plot size and `Year` as the future year.
  Alongside the predicted **Price per sqyd**, it calculates and displays:

  ```
  Estimated Total Land Cost = Predicted Price per sqyd × Plot_Size_sqyd
  ```

- Exposes a `/health` endpoint for uptime checks / deployment platforms.

## Model performance (test set)

| Metric | Value |
|---|---|
| MAE  | ₹233,138.40 |
| MSE  | 296,498,210,534.85 |
| RMSE | ₹544,516.49 |
| R²   | 0.8357 |

## Project structure

```
land_price_app/
├── app.py                 # Flask app (model loading, routes, form logic)
├── requirements.txt
├── model/
│   └── land_price_prediction_model.cbm
├── templates/
│   └── index.html         # Auto-generated form + result card
└── static/
    └── css/style.css      # Navy / steel-blue / gold theme
```

## Run locally

1. **Create a virtual environment (recommended)**

   ```bash
   python3 -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Make sure the model file is in place**

   ```
   model/land_price_prediction_model.cbm
   ```

4. **Run the app**

   ```bash
   python app.py
   ```

   The app starts on `http://localhost:5000`. Open it in a browser, fill in
   the form, and click **Predict Land Price**.

5. **Check the health endpoint**

   ```bash
   curl http://localhost:5000/health
   ```

   You should see something like:

   ```json
   {
     "status": "ok",
     "model_loaded": true,
     "model_path": "/.../model/land_price_prediction_model.cbm",
     "num_features": 89,
     "num_categorical_features": 14
   }
   ```

   (Exact `num_features` / `num_categorical_features` values come from your
   actual trained model.)

## Deploy to Render

1. Push this project (including `model/land_price_prediction_model.cbm`) to
   a Git repository.
2. On [Render](https://render.com), create a **New Web Service** and connect
   the repository.
3. Configure the service:
   - **Environment**: Python 3
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app`
4. Render sets the `PORT` environment variable automatically; Gunicorn binds
   to it by default, so no extra configuration is needed.
5. Once deployed, verify with `https://<your-service>.onrender.com/health`.

### Notes on the model file in deployment

The `.cbm` file in this project is ~19 MB. Render's default Git-based
deploys handle this fine, but if your repository host has file-size limits,
consider Git LFS, or download the model at build time via a build script
that writes it to `model/land_price_prediction_model.cbm` before
`gunicorn` starts.

## A note on how this was validated

This sandbox environment has no internet access, so the real `catboost`
package could not be `pip install`-ed here to run the model end-to-end.
Instead, the Flask app's full request/response cycle (form rendering,
field grouping, DataFrame construction, type casting, error handling, the
`/health` endpoint, and the currency formatting) was validated using a
drop-in stub that mimics CatBoost's `CatBoostRegressor` interface
(`load_model`, `feature_names_`, `get_cat_feature_indices`, `predict`),
built from the actual feature names extracted from your `.cbm` file. All
88 form fields (89 features minus `Record_ID`) rendered correctly, valid
and invalid submissions were both handled correctly, and the currency
math checked out.

**Before you deploy**, please run the app locally once with the real
`catboost` package installed (steps above) to confirm the real model loads
and predicts as expected — that's the one check that could only be done
in an environment with internet access to install `catboost` and the
CatBoost native library.
