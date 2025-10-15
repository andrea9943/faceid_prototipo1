import os
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from deepface import DeepFace

app = Flask(__name__)

UPLOAD_FOLDER = 'uploads'
KNOWN_FACES_DIR = 'known_faces'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    if request.method == "POST":
        if 'photo' not in request.files:
            error = "No se encontró el archivo en la petición."
            return render_template("index.html", error=error)
        
        file = request.files["photo"]
        if file.filename == '':
            error = "No se seleccionó ningún archivo de imagen."
            return render_template("index.html", error=error)

        if file:
            filename = secure_filename(file.filename)
            temp_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(temp_path)

            try:
                dfs = DeepFace.find(
                    img_path=temp_path,
                    db_path=KNOWN_FACES_DIR,
                    model_name="VGG-Face",      
                    distance_metric="cosine",     
                    enforce_detection=True     
                )
                
                found_dfs = [df for df in dfs if not df.empty]

                if found_dfs:
                    identity_path = found_dfs[0].iloc[0]['identity']
                    
                    name = os.path.splitext(os.path.basename(identity_path))[0]
                    name = name.replace("_", " ").title()
                    
                    result = f"Acceso permitido: {name}"
                else:
                    error = "Acceso denegado: Persona desconocida."

            except ValueError as e:
                error = "No se detectó ningún rostro en la imagen."
            except Exception as e:
                error = f"Ocurrió un error inesperado: {e}"
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
    
    return render_template("index.html", result=result, error=error)


if __name__ == "__main__":
    app.run(debug=True)
