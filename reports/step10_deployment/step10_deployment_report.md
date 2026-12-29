# Step 10 - API Deployment Report

## Deployment Summary
A FastAPI-based credit risk prediction API was developed using the final selected Candidate B LightGBM model.

## Model Integration
- Selected model: Candidate B
- Features: 180
- Calibration: Platt scaling
- Fallback model: Candidate C
- Scorecard: 300-900

## API Endpoints
- GET / : API information
- GET /health : Model health status
- POST /predict : Credit risk prediction

## Input Validation
- Exact feature count validation
- Missing feature rejection
- Extra feature rejection
- NaN and Infinity rejection
- Non-numeric input rejection

## Automated Testing
Test file: deployment/tests/test_api.py

Results:
- Root endpoint: PASSED
- Health endpoint: PASSED
- Valid prediction: PASSED
- Missing feature: PASSED
- Extra feature: PASSED

Total: 5 passed

## Deployment Files
- deployment/api/main.py
- deployment/tests/test_api.py
- deployment/README.md
- deployment/requirements.txt

## Limitations
- API accepts exactly 180 preprocessed features, not raw applicant details.
- Policy decisions are not evaluated.
- Validation uses the existing project validation dataset.
- No external or production deployment validation has been performed.
- Authentication, production security and monitoring are not implemented.

## Conclusion
The local FastAPI research prototype is implemented and its five automated tests pass. It is not ready for real-world lending decisions or production deployment.
