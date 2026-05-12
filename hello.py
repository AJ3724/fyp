from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app) # This allows the browser to talk to your server

@app.route('/hello', methods=['POST'])
def hello():
    # Use .get_json() to parse the JSON you sent via AJAX
    data = request.get_json()
    name = data.get('name', 'Guest')
    return jsonify({"greeting": f"Hello, {name}!"})

if __name__ == '__main__':
    app.run(debug=True)