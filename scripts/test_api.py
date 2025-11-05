"""
Test the Heart Disease Prediction API
"""
import requests
import json

# API base URL
BASE_URL = "http://127.0.0.1:8000"

def test_root():
    """Test root endpoint."""
    print("\n" + "="*60)
    print("Testing Root Endpoint")
    print("="*60)
    response = requests.get(f"{BASE_URL}/")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    return response.status_code == 200

def test_health():
    """Test health endpoint."""
    print("\n" + "="*60)
    print("Testing Health Endpoint")
    print("="*60)
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    return response.status_code == 200

def test_prediction():
    """Test prediction endpoint with sample data."""
    print("\n" + "="*60)
    print("Testing Prediction Endpoint")
    print("="*60)
    
    # Sample patient data (high risk)
    high_risk_patient = {
        "age": 63,
        "sex": 1,
        "cp": 3,
        "trestbps": 145,
        "chol": 233,
        "fbs": 1,
        "restecg": 0,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 2.3,
        "slope": 0,
        "ca": 0,
        "thal": 1
    }
    
    print("\n📋 High Risk Patient Data:")
    print(json.dumps(high_risk_patient, indent=2))
    
    response = requests.post(f"{BASE_URL}/predict", json=high_risk_patient)
    print(f"\n✅ Status Code: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print(f"\n🎯 Prediction Results:")
        print(f"   Prediction: {'Heart Disease' if result['prediction'] == 1 else 'No Heart Disease'}")
        print(f"   Probability: {result['probability']:.2%}")
        print(f"   Risk Level: {result['risk_level']}")
        print(f"   Confidence: {result['confidence']:.2%}")
    else:
        print(f"❌ Error: {response.text}")
    
    # Sample patient data (low risk)
    print("\n" + "-"*60)
    low_risk_patient = {
        "age": 35,
        "sex": 0,
        "cp": 0,
        "trestbps": 120,
        "chol": 180,
        "fbs": 0,
        "restecg": 0,
        "thalach": 180,
        "exang": 0,
        "oldpeak": 0.0,
        "slope": 2,
        "ca": 0,
        "thal": 2
    }
    
    print("\n📋 Low Risk Patient Data:")
    print(json.dumps(low_risk_patient, indent=2))
    
    response = requests.post(f"{BASE_URL}/predict", json=low_risk_patient)
    print(f"\n✅ Status Code: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print(f"\n🎯 Prediction Results:")
        print(f"   Prediction: {'Heart Disease' if result['prediction'] == 1 else 'No Heart Disease'}")
        print(f"   Probability: {result['probability']:.2%}")
        print(f"   Risk Level: {result['risk_level']}")
        print(f"   Confidence: {result['confidence']:.2%}")
    else:
        print(f"❌ Error: {response.text}")
    
    return response.status_code == 200

def main():
    """Run all tests."""
    print("\n" + "="*60)
    print("HEART DISEASE PREDICTION API - TEST SUITE")
    print("="*60)
    
    try:
        # Test endpoints
        root_ok = test_root()
        health_ok = test_health()
        predict_ok = test_prediction()
        
        # Summary
        print("\n" + "="*60)
        print("TEST SUMMARY")
        print("="*60)
        print(f"Root Endpoint: {'✅ PASS' if root_ok else '❌ FAIL'}")
        print(f"Health Endpoint: {'✅ PASS' if health_ok else '❌ FAIL'}")
        print(f"Prediction Endpoint: {'✅ PASS' if predict_ok else '❌ FAIL'}")
        
        if root_ok and health_ok and predict_ok:
            print("\n🎉 All tests passed!")
        else:
            print("\n⚠️  Some tests failed!")
        
    except requests.exceptions.ConnectionError:
        print("\n❌ ERROR: Could not connect to API server!")
        print("Make sure the server is running:")
        print("  python -m uvicorn api.app:app --reload")

if __name__ == "__main__":
    main()
