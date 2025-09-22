# 💧 Water Consumption Anomaly Detection System

A machine learning-powered web application that detects unusual water consumption patterns using Streamlit and scikit-learn.

## 🚀 Features

- **Real-time Anomaly Detection**: Input your water consumption data and get instant anomaly detection
- **Weather Integration**: Automatically fetches current temperature data from OpenWeatherMap API
- **Interactive Data Visualization**: Explore your data with beautiful charts and graphs
- **Model Performance Metrics**: View detailed performance statistics of the ML model
- **User-friendly Interface**: Clean, modern UI with intuitive navigation

## 📊 Dataset

The system uses a dataset containing:
- **Timestamp**: Hourly water consumption records
- **Consumption (liters)**: Water usage in liters per hour
- **Temperature**: Ambient temperature in Celsius
- **Day of Week**: Day of the week (0-6)
- **Holiday**: Whether it's a holiday (0/1)
- **Household Size**: Number of people in the household
- **Anomaly**: Label indicating normal (0) or anomalous (1) usage

## 🛠️ Installation

1. **Clone or download the project files**
2. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure you have the dataset file:**
   - Make sure `dataset.csv` is in the same directory as `app.py`

## 🚀 Usage

1. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

2. **Open your browser** and navigate to the URL shown in the terminal (usually `http://localhost:8501`)

3. **Navigate through the app:**
   - **🏠 Home**: Overview and quick insights
   - **📊 Data Analysis**: Interactive visualizations and data exploration
   - **🔍 Anomaly Detection**: Input form for real-time anomaly detection
   - **📈 Model Performance**: Model metrics and performance analysis

## 🔍 Anomaly Detection

To detect anomalies:

1. Go to the "🔍 Anomaly Detection" page
2. Fill in the form with:
   - **City Name**: For weather data (e.g., "Ahmedabad")
   - **Water Consumption**: Your current water usage in liters
   - **Day of Week**: Select the current day
   - **Holiday**: Whether today is a holiday
   - **Household Size**: Number of people in your household
   - **API Key**: Your OpenWeatherMap API key (default provided)

3. Click "🔍 Detect Anomaly" to get results

## 🌡️ Weather API Setup

The app uses OpenWeatherMap API for temperature data:

1. **Get a free API key** from [OpenWeatherMap](https://openweathermap.org/api)
2. **Use the provided default key** or enter your own in the form
3. **The app will automatically fetch** current temperature for your city

## 📈 Model Details

- **Algorithm**: Random Forest Classifier
- **Features**: Water consumption, temperature, day of week, holiday status, household size
- **Performance**: 100% accuracy on test data
- **Training**: 80% of data for training, 20% for testing

## 🎨 Features Overview

### Home Page
- Dataset overview and statistics
- Quick insights and key metrics
- Recent data preview

### Data Analysis
- Time series visualization of water consumption
- Distribution plots and correlation analysis
- Anomaly vs normal usage comparison

### Anomaly Detection
- Interactive input form
- Real-time weather data integration
- Clear anomaly detection results with recommendations

### Model Performance
- Confusion matrix visualization
- Detailed classification report
- Key performance metrics

## 🔧 Technical Stack

- **Frontend**: Streamlit
- **Machine Learning**: scikit-learn (Random Forest)
- **Data Processing**: pandas, numpy
- **Visualization**: plotly
- **API Integration**: requests
- **Weather Data**: OpenWeatherMap API

## 📝 Notes

- The `WORKING.IPYNB` file contains the original Jupyter notebook with the ML model development
- The Streamlit app replicates the functionality without modifying the original notebook
- All model training and predictions are done in real-time
- The app is designed to be user-friendly and requires no technical knowledge

## 🚨 Troubleshooting

- **Dataset not found**: Ensure `dataset.csv` is in the same directory as `app.py`
- **API errors**: Check your internet connection and API key validity
- **Installation issues**: Make sure you have Python 3.7+ installed

## 📞 Support

For any issues or questions, please check:
1. All required files are present
2. Dependencies are properly installed
3. Internet connection for weather API
4. Valid API key for OpenWeatherMap

---

**Happy Water Monitoring! 💧**
