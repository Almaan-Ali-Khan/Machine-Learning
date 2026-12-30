# Placement Prediction App

A machine learning web application built with **scikit-learn** and **Streamlit** that predicts whether a student will get placed based on their **CGPA** and **IQ**.

## Project Structure

```text
Machine-Learning/
├── Toy_Project/
│   ├── main.py          # Model training, scaling, and serialization
│   ├── app.py           # Streamlit web application
│   ├── placement.csv    # Dataset
│   └── web.pkl          # Saved Logistic Regression model & StandardScaler
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
```

## Setup & Local Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Almaan-Ali-Khan/Machine-Learning.git
   cd Machine-Learning
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit app:**
   ```bash
   streamlit run Toy_Project/app.py
   ```
