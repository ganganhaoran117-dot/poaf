# Render Deployment

Render can host this Streamlit app as a web service.

Build command:

```bash
pip install -r requirements.txt
```

Start command:

```bash
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

Make sure the `models/` directory is included in the deployed repository or mounted storage.

