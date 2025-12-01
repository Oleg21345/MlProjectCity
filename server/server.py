from flask import Flask, request, jsonify, render_template
import util
import os

template_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'templates')
app = Flask(__name__, template_folder=template_dir)

@app.route('/')
def home():
    locations = util.get_location_names()
    return render_template('index.html', locations=locations)

@app.route('/predict_home_price', methods=['POST'])
def predict_home_price():
    total_sqft = float(request.form['total_sqft'])
    location = request.form['location']
    bhk = int(request.form['bhk'])
    bath = int(request.form['bath'])

    response = util.get_estimated_price(location, total_sqft, bhk, bath)
    return render_template('index.html', locations=util.get_location_names(),
                           estimated_price=response,
                           total_sqft=total_sqft,
                           bhk=bhk,
                           bath=bath,
                           selected_location=location)

if __name__ == "__main__":
    util.load_saved_artifacts()
    app.run(debug=True)
