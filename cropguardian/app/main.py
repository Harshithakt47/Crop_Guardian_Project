from flask import Flask, redirect, render_template, request, jsonify, url_for, flash
import os
from werkzeug.utils import secure_filename
import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
from utils.disease_config import DISEASE_CLASSES, PLANT_TYPES
from utils.image_processing import ImageProcessor
from collections import defaultdict
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime
from functools import wraps
from flask import session
import re
from flask import flash, redirect, url_for, render_template



template_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'templates'))
static_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'static'))
app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)




app.secret_key = 'thisisasecretkey' 

app.config['SECRET_KEY'] = 'thisisasecretkey' 
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///plant_disease.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = os.path.join(static_dir, 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 


db = SQLAlchemy(app)


class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
        
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

image_processor = ImageProcessor()

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

DISEASE_CLASSES = {
    'Barley': ['Healthy', 'Net Blotch', 'Scald'],
    'Corn': ['Healthy', 'Blight', 'Green Leaf Spot'],
    'Rice': ['Healthy', 'Brown Spot', 'Rice Blast'],
    'Wheat': ['Healthy', 'Septoria', 'Yellow Rust']
}




WEATHER_TYPES = ['Rainy', 'Sunny', 'Winter', 'Autumn', 'Summer', 'Spring']

PLANT_TYPES = ['Barley', 'Corn', 'Rice', 'Wheat']


WEATHER_DISEASE_MAPPING = {
    'Rainy': {
        'diseases': [
            {'name': 'Rice Blast', 'probability': 85, 'affected_plants': ['Rice']},
            {'name': 'Net Blotch', 'probability': 75, 'affected_plants': ['Barley']},
            {'name': 'Brown Spot', 'probability': 70, 'affected_plants': ['Rice']},
            {'name': 'Septoria', 'probability': 65, 'affected_plants': ['Wheat']}
        ],
        'conditions': {
            'humidity': '80-95%',
            'temperature': '15-25°C',
            'rainfall': 'High'
        }
    },
    'Sunny': {
        'diseases': [
            {'name': 'Yellow Rust', 'probability': 75, 'affected_plants': ['Wheat']},
            {'name': 'Corn Blight', 'probability': 70, 'affected_plants': ['Corn']},
            {'name': 'Green Leaf Spot', 'probability': 65, 'affected_plants': ['Corn']},
            {'name': 'Scald', 'probability': 60, 'affected_plants': ['Barley']}
        ],
        'conditions': {
            'humidity': '30-50%',
            'temperature': '25-35°C',
            'sunlight': 'High'
        }
    },
    'Winter': {
        'diseases': [
            {'name': 'Yellow Rust', 'probability': 80, 'affected_plants': ['Wheat']},
            {'name': 'Net Blotch', 'probability': 70, 'affected_plants': ['Barley']},
            {'name': 'Septoria', 'probability': 65, 'affected_plants': ['Wheat']},
            {'name': 'Scald', 'probability': 60, 'affected_plants': ['Barley']}
        ],
        'conditions': {
            'humidity': '60-75%',
            'temperature': '-5-10°C',
            'snowfall': 'Moderate'
        }
    },
    'Spring': {
        'diseases': [
            {'name': 'Green Leaf Spot', 'probability': 75, 'affected_plants': ['Corn']},
            {'name': 'Brown Spot', 'probability': 70, 'affected_plants': ['Rice']},
            {'name': 'Net Blotch', 'probability': 65, 'affected_plants': ['Barley']},
            {'name': 'Septoria', 'probability': 60, 'affected_plants': ['Wheat']}
        ],
        'conditions': {
            'humidity': '65-80%',
            'temperature': '15-22°C',
            'rainfall': 'Moderate'
        }
    },
    'Summer': {
        'diseases': [
            {'name': 'Corn Blight', 'probability': 80, 'affected_plants': ['Corn']},
            {'name': 'Rice Blast', 'probability': 75, 'affected_plants': ['Rice']},
            {'name': 'Brown Spot', 'probability': 70, 'affected_plants': ['Rice']},
            {'name': 'Green Leaf Spot', 'probability': 65, 'affected_plants': ['Corn']}
        ],
        'conditions': {
            'humidity': '50-70%',
            'temperature': '25-35°C',
            'sunlight': 'Very High'
        }
    },
    'Autumn': {
        'diseases': [
            {'name': 'Septoria', 'probability': 75, 'affected_plants': ['Wheat']},
            {'name': 'Scald', 'probability': 70, 'affected_plants': ['Barley']},
            {'name': 'Net Blotch', 'probability': 65, 'affected_plants': ['Barley']},
            {'name': 'Yellow Rust', 'probability': 60, 'affected_plants': ['Wheat']}
        ],
        'conditions': {
            'humidity': '70-85%',
            'temperature': '10-20°C',
            'rainfall': 'Moderate to High'
        }
    }


}


DISEASE_RECOMMENDATIONS = {
    # Barley Diseases
    'Net Blotch': {
        'pesticides': [
            {
                'name': 'Propiconazole',
                'application_rate': '0.5-1.0 L/ha',
                'frequency': 'Every 14-21 days',
                'notes': 'Apply at first sign of disease. Maximum 2 applications per season.'
            },
            {
                'name': 'Azoxystrobin',
                'application_rate': '0.6-0.9 L/ha',
                'frequency': 'Every 14 days',
                'notes': 'Best applied preventatively or at early disease onset.'
            }
        ],
        'cultural_practices': [
            'Implement crop rotation with non-host crops for at least 2 years',
            'Use disease-resistant barley varieties when available',
            'Remove or bury infected crop debris',
            'Ensure proper spacing between plants for good air circulation',
            'Avoid overhead irrigation to reduce leaf wetness'
        ],
        'prevention': [
            'Use certified disease-free seed',
            'Plant early in the growing season',
            'Monitor fields regularly for early signs of infection',
            'Maintain balanced soil nutrition'
        ]
    },
    'Scald': {
        'pesticides': [
            {
                'name': 'Tebuconazole',
                'application_rate': '0.5-0.75 L/ha',
                'frequency': 'Every 21 days',
                'notes': 'Apply when disease first appears. Maximum 2 applications per season.'
            },
            {
                'name': 'Pyraclostrobin',
                'application_rate': '0.4-0.8 L/ha',
                'frequency': 'Every 14-21 days',
                'notes': 'Most effective when applied early in disease development.'
            }
        ],
        'cultural_practices': [
            'Practice crop rotation for 2-3 years',
            'Plant resistant varieties',
            'Maintain proper plant spacing',
            'Remove volunteer barley plants',
            'Manage irrigation to minimize leaf wetness'
        ],
        'prevention': [
            'Use clean, treated seed',
            'Avoid planting in fields with recent barley history',
            'Control volunteer barley plants',
            'Scout fields regularly'
        ]
    },


    'Blight': {
        'pesticides': [
            {
                'name': 'Mancozeb',
                'application_rate': '1.6-2.4 kg/ha',
                'frequency': 'Every 7-14 days',
                'notes': 'Begin applications when disease first appears.'
            },
            {
                'name': 'Chlorothalonil',
                'application_rate': '1.5-2.0 L/ha',
                'frequency': 'Every 7-14 days',
                'notes': 'Maximum 3 applications per season.'
            }
        ],
        'cultural_practices': [
            'Remove and destroy infected plant debris',
            'Improve air circulation through proper plant spacing',
            'Avoid overhead irrigation',
            'Practice crop rotation with non-host crops',
            'Control weeds that may harbor the disease'
        ],
        'prevention': [
            'Plant resistant hybrids',
            'Ensure balanced soil fertility',
            'Avoid mechanical injury to plants',
            'Monitor fields regularly'
        ]
    },
    'Green Leaf Spot': {
        'pesticides': [
            {
                'name': 'Pyraclostrobin + Metconazole',
                'application_rate': '0.75-1.0 L/ha',
                'frequency': 'Every 14-21 days',
                'notes': 'Apply at first sign of disease or when conditions favor disease development.'
            },
            {
                'name': 'Azoxystrobin + Propiconazole',
                'application_rate': '0.75-1.0 L/ha',
                'frequency': 'Every 14 days',
                'notes': 'Maximum 2 applications per season.'
            }
        ],
        'cultural_practices': [
            'Rotate with non-host crops for 1-2 years',
            'Till soil to bury crop residue',
            'Maintain proper plant nutrition',
            'Ensure adequate spacing between plants',
            'Control weeds and volunteer corn'
        ],
        'prevention': [
            'Select resistant hybrids',
            'Plant in well-drained soils',
            'Avoid excessive nitrogen application',
            'Regular field monitoring'
        ]
    },

    # Rice Diseases
    'Brown Spot': {
        'pesticides': [
            {
                'name': 'Trifloxystrobin + Tebuconazole',
                'application_rate': '0.6-0.75 L/ha',
                'frequency': 'Every 14-21 days',
                'notes': 'Apply at first sign of disease. Maximum 2 applications per season.'
            },
            {
                'name': 'Carbendazim',
                'application_rate': '1.0-1.5 L/ha',
                'frequency': 'Every 14 days',
                'notes': 'Best used as preventive treatment.'
            }
        ],
        'cultural_practices': [
            'Maintain proper water management',
            'Apply balanced fertilization',
            'Remove weed hosts',
            'Proper spacing between plants',
            'Clean field equipment between uses'
        ],
        'prevention': [
            'Use disease-free seeds',
            'Treat seeds with fungicides before planting',
            'Maintain optimal soil fertility',
            'Monitor nutrient levels regularly'
        ]
    },
    'Rice Blast': {
        'pesticides': [
            {
                'name': 'Tricyclazole',
                'application_rate': '0.4-0.6 kg/ha',
                'frequency': 'Every 10-14 days',
                'notes': 'Begin application before disease development.'
            },
            {
                'name': 'Isoprothiolane',
                'application_rate': '1.0-1.5 L/ha',
                'frequency': 'Every 14 days',
                'notes': 'Apply during susceptible growth stages.'
            }
        ],
        'cultural_practices': [
            'Avoid excessive nitrogen fertilization',
            'Maintain continuous flooding in paddy',
            'Remove infected plants and debris',
            'Proper timing of planting',
            'Control relative humidity in canopy'
        ],
        'prevention': [
            'Plant resistant varieties',
            'Use silicon fertilizers',
            'Avoid dense planting',
            'Regular monitoring of weather conditions'
        ]
    },


    'Septoria': {
        'pesticides': [
            {
                'name': 'Epoxiconazole + Pyraclostrobin',
                'application_rate': '0.8-1.2 L/ha',
                'frequency': 'Every 21 days',
                'notes': 'Apply at first sign of disease on upper leaves.'
            },
            {
                'name': 'Prothioconazole',
                'application_rate': '0.6-0.8 L/ha',
                'frequency': 'Every 14-21 days',
                'notes': 'Maximum 2 applications per season.'
            }
        ],
        'cultural_practices': [
            'Rotate crops for 1-2 years',
            'Remove or bury crop debris',
            'Control volunteer wheat',
            'Proper plant spacing',
            'Balanced fertilization'
        ],
        'prevention': [
            'Use resistant varieties',
            'Plant certified disease-free seed',
            'Early planting when possible',
            'Regular field scouting'
        ]
    },
    'Yellow Rust': {
        'pesticides': [
            {
                'name': 'Tebuconazole + Prothioconazole',
                'application_rate': '0.6-0.8 L/ha',
                'frequency': 'Every 14-21 days',
                'notes': 'Apply at first signs of disease. Repeat if conditions favor disease.'
            },
            {
                'name': 'Azoxystrobin + Cyproconazole',
                'application_rate': '0.75-1.0 L/ha',
                'frequency': 'Every 21 days',
                'notes': 'Best results when applied preventatively.'
            }
        ],
        'cultural_practices': [
            'Remove volunteer wheat plants',
            'Practice crop rotation',
            'Avoid over-fertilization with nitrogen',
            'Maintain proper plant spacing',
            'Monitor temperature and humidity'
        ],
        'prevention': [
            'Plant resistant varieties',
            'Early planting to avoid peak disease periods',
            'Regular field monitoring',
            'Balanced soil nutrition'
        ]
    }
}



models = {}
model_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'utils', 'saved_models'))
for plant_type in PLANT_TYPES:
    model_path = os.path.join(model_dir, f'{plant_type}_model.h5')
    if os.path.exists(model_path):
        models[plant_type] = load_model(model_path)
    else:
        print(f"Warning: Model not found for {plant_type} at {model_path}")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login to access this page', 'error')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

@app.route('/')
def index():
    return redirect(url_for('dashboard'))

@app.route('/dashboard')
@login_required
def dashboard():
    try:

        stats = {
            'total_scans': 150,
            'healthy_count': 120,
            'infected_count': 30,
            'success_rate': 80
        }
        
        recent_scans = [
            {
                'date': '2024-02-06',
                'plant_type': 'Wheat',
                'status': 'Healthy',
                'confidence': 95
            }
        ]
        
        plant_distribution = {
            'labels': ['Wheat', 'Corn', 'Barley', 'Rice'],
            'data': [30, 25, 20, 15]
        }
        
        return render_template('dashboard.html', 
                             stats=stats,
                             recent_scans=recent_scans,
                             plant_distribution=plant_distribution)
    except Exception as e:
        print(f"Error in dashboard: {str(e)}")
        return render_template('error.html', error="Failed to load dashboard")
    
def validate_name(name):
    if not re.match("^[a-zA-Z]+(([',. -][a-zA-Z ])?[a-zA-Z]*)*$", name):
        return False
    return 2 <= len(name) <= 50

def validate_email(email):
    return re.match(r"^[^\s@]+@[^\s@]+\.[^\s@]+$", email)

def validate_password(password):
    if len(password) < 8:
        return False
    if not re.search("[a-zA-Z]", password):
        return False
    if not re.search("[0-9]", password):
        return False
    if not re.search("[@$!%*#?&]", password):
        return False
    return True

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        errors = []
        
  
        if not validate_name(name):
            errors.append('Invalid name format. Please use 2-50 characters, letters only.')
        

        if not validate_email(email):
            errors.append('Invalid email address.')
            

        if User.query.filter_by(email=email).first():
            errors.append('Email already registered.')
            
   
        if not validate_password(password):
            errors.append('Password must be at least 8 characters long and include letters, numbers, and special characters.')
            
 
        if password != confirm_password:
            errors.append('Passwords do not match.')
            
        if errors:
            for error in errors:
                flash(error, 'error')
            return redirect(url_for('signup'))
            
   
        try:
            user = User(name=name, email=email)
            user.set_password(password)
            db.session.add(user)
            db.session.commit()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        except Exception as e:
            db.session.rollback()
            flash('An error occurred during registration. Please try again.', 'error')
            return redirect(url_for('signup'))
            
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        if not all([email, password]):
            flash('All fields are required', 'error')
            return redirect(url_for('login'))
            
        user = User.query.filter_by(email=email).first()
        
        if user and user.check_password(password):
            session['user_id'] = user.id
            session['user_name'] = user.name
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid email or password', 'error')
            return redirect(url_for('login'))
            
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out', 'success')
    return redirect(url_for('login'))

@app.route('/weather')
@login_required
def weather():
    selected_weather = request.args.get('type', 'Rainy') 
    
    weather_data = WEATHER_DISEASE_MAPPING.get(selected_weather, {})
    

    diseases = weather_data.get('diseases', [])
    conditions = weather_data.get('conditions', {})
    

    plant_distribution = defaultdict(int)
    for disease in diseases:
        for plant in disease['affected_plants']:
            plant_distribution[plant] += 1
    
  
    chart_data = {
        'disease_probabilities': {
            'labels': [d['name'] for d in diseases],
            'data': [d['probability'] for d in diseases]
        },
        'plant_distribution': {
            'labels': list(plant_distribution.keys()),
            'data': list(plant_distribution.values())
        }
    }
    
    return render_template('weather.html',
                         weather_types=WEATHER_TYPES,
                         selected_weather=selected_weather,
                         diseases=diseases,
                         conditions=conditions,
                         chart_data=chart_data)

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    if request.method == 'GET':
        return render_template('predict.html', plant_types=PLANT_TYPES)
    
    try:
        if 'file' not in request.files:
            flash('No file uploaded', 'error')
            return redirect(request.url)
        
        file = request.files['file']
        plant_type = request.form.get('plant_type')
        
        print(f"Processing upload for plant type: {plant_type}")
        
        if file.filename == '':
            flash('No selected file', 'error')
            return redirect(request.url)
        
        if plant_type not in PLANT_TYPES:
            flash('Invalid plant type', 'error')
            return redirect(request.url)
        
        if not allowed_file(file.filename):
            flash('Invalid file type. Please upload JPG, JPEG or PNG', 'error')
            return redirect(request.url)
        
        try:
      
            file.seek(0)
            
  
            print("Processing image...")
            img_array = image_processor.load_and_preprocess_file(file)
            
   
            if img_array is None or img_array.size == 0:
                raise ValueError("Image processing failed - empty array")
                
            print(f"Image processed successfully. Shape: {img_array.shape}")
            
  
            if plant_type not in models:
                raise ValueError(f"Model not found for {plant_type}")
            
            model = models[plant_type]
            
        
            print("Making prediction...")
            predictions = model.predict(img_array, verbose=1)
            print(f"Raw predictions shape: {predictions.shape}")
            print(f"Raw predictions: {predictions}")
            
        
            if len(predictions) == 0 or len(predictions[0]) != len(DISEASE_CLASSES[plant_type]):
                raise ValueError(f"Invalid prediction shape. Expected {len(DISEASE_CLASSES[plant_type])} classes, got {len(predictions[0]) if len(predictions) > 0 else 0}")
            
      
            predicted_class = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class])
            
            print(f"Predicted class index: {predicted_class}")
            print(f"Confidence: {confidence}")
            
   
            disease_name = DISEASE_CLASSES[plant_type][predicted_class]
            print(f"Disease name: {disease_name}")
            
      
            filename = f"{plant_type}_{secure_filename(file.filename)}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.seek(0)
            file.save(filepath)
            
     
            disease_recommendations = DISEASE_RECOMMENDATIONS.get(disease_name, {
                'pesticides': [],
                'cultural_practices': [
                    'Consult with a local agricultural expert',
                    'Monitor the affected area closely',
                    'Document the spread and symptoms'
                ],
                'prevention': [
                    'Implement regular crop monitoring',
                    'Maintain field hygiene',
                    'Consider resistant varieties for future plantings'
                ]
            })
            
    
            result = {
                'plant_type': plant_type,
                'disease': disease_name,
                'confidence': confidence
            }
            
    
            relative_path = f"uploads/{filename}"
            
            return render_template('result.html',
                                result=result,
                                image_path=relative_path,
                                recommendations=disease_recommendations)
                
        except ValueError as ve:
            print(f"ValueError during prediction: {str(ve)}")
            flash(str(ve), 'error')
            return redirect(request.url)
        except Exception as e:
            print(f"Error during processing: {str(e)}")
            import traceback
            traceback.print_exc()
            flash('Error processing image. Please try again.', 'error')
            return redirect(request.url)
            
    except Exception as e:
        print(f"Error in predict route: {str(e)}")
        import traceback
        traceback.print_exc()
        flash('Error processing request. Please try again.', 'error')
        return redirect(request.url)
    


@app.errorhandler(404)
def not_found_error(error):
    return render_template('error.html', error="Page not found"), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('error.html', error="Internal server error"), 500

if __name__ == '__main__':
   
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    

    print(f"Template directory: {template_dir}")
    print(f"Static directory: {static_dir}")
    print(f"Upload directory: {app.config['UPLOAD_FOLDER']}")

    with app.app_context():
        db.create_all()
    
    app.run(debug=True)


