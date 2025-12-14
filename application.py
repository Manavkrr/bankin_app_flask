import pickle
from flask import Flask,render_template,request
import pandas as pd

model=pickle.load(open('RF_model_example.pkl','rb'))

app = Flask(__name__)

@app.route('/',methods=["GET","POST"])
def index():
    if request.method == "GET":
        return render_template('index.html')
    else:
        form_inouts = pd.DataFrame(request.form.to_dict(),index=[0])
        prediction = model.predict(form_inouts.astype(float))
        # return form_inouts.to_html()
        return str(prediction)



if __name__ =="__main__":
    app.run(debug=True)

