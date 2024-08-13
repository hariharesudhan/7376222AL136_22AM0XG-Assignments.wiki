1. Account Creation on GitHub, Docker and LinkedIn
2. Image of Docker Engine in Desktop
![Screenshot 2024-08-12 111432](https://github.com/user-attachments/assets/9c6f1684-e4cd-422c-8cd9-5106b4799a8c)
3. docker CLI commands
docker version
![docker version](https://github.com/user-attachments/assets/4e5b4972-0d56-4d9d-afa7-49f6366a86fc)
4. docker compose version
![docker compose version](https://github.com/user-attachments/assets/b3923dfa-3692-4bdc-afbc-7b9c02a01196)
5. docker info
![docker info](https://github.com/user-attachments/assets/49c202b3-1778-447f-9b39-89c4a28bb159)
6. docker help
![docker help](https://github.com/user-attachments/assets/dac08de6-a798-4771-a8b9-5c4eb9ce7859)
7. docker login
![docker login](https://github.com/user-attachments/assets/3e9eee0b-0216-42c9-9060-768a03cffd17)
8. docker logout
![docker logout](https://github.com/user-attachments/assets/3289cd7d-a8c0-4c40-8fd3-3b5d8091ccc1)
9. docker pull
![docker pull](https://github.com/user-attachments/assets/da0e3d08-d3fb-40f3-b26f-d1a0517d003f)
10. docker ps
![docker ps  ](https://github.com/user-attachments/assets/61581417-7cdb-459f-b1c6-0f027baa9c16)
11. docker ps -a
![docker ps -a](https://github.com/user-attachments/assets/816d32d2-24fc-4208-86d7-7574f2aa77fb)
12. docker start
![docker start](https://github.com/user-attachments/assets/381a13c5-8722-4e92-b192-c7f759e52de4)
13. docker restart
![docker restart](https://github.com/user-attachments/assets/e8dbee6c-46be-4282-a1b0-73878e618d5c)
14. docker stop
![docker stop](https://github.com/user-attachments/assets/589031c5-2bbe-4740-8327-7063f83a5cff)
15. docker run -itd nginx
![docker run -itd nginx](https://github.com/user-attachments/assets/2a1983b2-458d-4e38-a744-c5dc3cd40358)
16. docker run -itd -p 7777:80 nginx
![docker run -itd -p nginx](https://github.com/user-attachments/assets/6a2b0cbc-1b40-4360-b810-b4e07d906616)
17. docker rm container_id
![docker rm container_id](https://github.com/user-attachments/assets/facac324-4327-4455-bf72-cb62dd1d1382)
18. docker rmi image_name
![docker rmi imagename](https://github.com/user-attachments/assets/872290c4-19a4-4347-b35d-ed0a2d2a10dd)
19. docker search nginx
![docker search image_name](https://github.com/user-attachments/assets/91a3c9df-364c-4674-86be-cb854438cd98)
20. nginx server on local browser
![nginx server container running output](https://github.com/user-attachments/assets/086768b3-8cd1-40ec-85ef-b608e4128c21)
21. docker inspect image_name
![docker inspect](https://github.com/user-attachments/assets/e500e1ea-1fcd-49b2-aa3f-01e95c157f17)
22. docker save
![docker save](https://github.com/user-attachments/assets/22f1ecba-c09f-409b-a85d-b553bf9b8dfd)
23. docker load
![docker load](https://github.com/user-attachments/assets/ea2ad2be-0dbe-4a58-8dbb-d12c993bd88c)
24. docker exec -it container_id /bin/bash
![docker exec](https://github.com/user-attachments/assets/bb7a9082-22f3-4a37-a2ee-bef53ff6c67b)
25. docker rename old_container new_container
![docker rename](https://github.com/user-attachments/assets/227fa97a-3142-44bb-b9f3-a9bab2dae6a5)
26. docker history image_name
![docker history](https://github.com/user-attachments/assets/bb2b9f02-b1b6-4c70-b606-621b633f3e52)
27. docker rename my_container new_container
![docker rename](https://github.com/user-attachments/assets/7fd58518-5407-4dad-86e2-aa783ca1553f)
28. docker system prune
29. docker build -t username/anyname
![docker build](https://github.com/user-attachments/assets/4d6f059e-5f0a-4faa-85f2-e7d07ffcb878)
30. docker run -p -d any_port:expose_port containername
31. docker kill


### Docker Compose Methods:
1. docker compose version
![docker compose version](https://github.com/user-attachments/assets/a1c9954a-628b-4868-9ca3-db9b482b629d)
2. docker compose up -d
![docker compose up -d](https://github.com/user-attachments/assets/dcc9fd44-3d48-4c57-9865-a8ad1232b8a8)
3. docker compose down
4. docker compose restart
![docker compose restart](https://github.com/user-attachments/assets/a2df5677-34b5-4308-8456-835710bffd5f)
5. docker compose ps
![docker compose ps](https://github.com/user-attachments/assets/3e9b41d4-40e3-4059-966a-87cfb0ad7b27)
6. docker compose logs
![docker compose logs](https://github.com/user-attachments/assets/039c084e-9613-4f4e-8263-27748d0eee14)

### compose.yml
`version: '3'
services:
  nginx:
    image: "nginx:latest"
    container_name: nginx_container
    restart: always
    ports:
      - "7777:80"
  httpd:
    image: "httpd:latest"
    container_name: httpd_container
    restart: always
    ports:
      - "8888:80"`

## Deploying a Machine Learning Model into Docker by converting into image and running in the container:
app.py
`from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
iris = datasets.load_iris()
X = iris.data
y = iris.target

# Split dataset into training set and test set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# Create a Gaussian Classifier
clf = RandomForestClassifier()

# Train the model using the training sets
clf.fit(X_train, y_train)

# Predict the response for test dataset
y_pred = clf.predict(X_test)

# Model Accuracy, how often is the classifier correct?
print(f"Accuracy: {accuracy_score(y_test, y_pred)}")

# Save the trained model
joblib.dump(clf, 'iris_model.pkl')
print("Model saved!")`

### Dockerfile
`FROM python:3.11-slim-buster

#Setting the work directory in the container
WORKDIR /Daytwo

#Copy teh current directory contents into the container at /basic flask app
COPY . /Daytwo/

#Install any needed packages specified in requirements
RUN pip install --no-cache-dir numpy scikit-learn joblib

#Make port 5000 available to the world outside the container
EXPOSE 5001

#Define environment variable
ENV APP=app.py

#Run app.py when the container launches
CMD ["python", "app.py"]`

### Output : 
![ML model accuracy](https://github.com/user-attachments/assets/e3f084de-141a-4d2d-b9fa-9218317c103f)
![ml model docker image](https://github.com/user-attachments/assets/d622c73c-fc90-4692-9676-9ffd17bb5f02)

## Flask Application 
`from flask import Flask
app = Flask(__name__)

@app.route('/')
def hello_world():
    return "Hai Guys, I am hari!"

@app.route('/myinfo')
def print_details():
    name = "Hari Hare Sudhan TA"
    regno = "7376222AL136"
    profession = "Student of BIT Sathyamangalam"
    department = "AIML"
    return f"<h2>Details:</h2><p>Name: {name}</p><p>Reg No: {regno}</p><p>Profession: {profession}</p><p>Department: {department}</p>"

if __name__ == '__main__':
    app.run(debug=True)`

### Docker file
`FROM python:3.11-slim

#Setting the work directory in the container
WORKDIR /onecredit

#Copy teh current directory contents into the container at /basic flask app
COPY . /onecredit/

#Install any needed packages specified in requirements
RUN pip install --no-cache-dir flask

#Make port 5000 available to the world outside the container
EXPOSE 5000

#Define environment variable
ENV FLASK_APP=basic_flask_application.py

#Run app.py when the container launches
CMD ["flask", "run","--host=0.0.0.0"]`

### Output : 
![basic flask app](https://github.com/user-attachments/assets/5770b18b-2d49-4224-b714-e6649c824126)
 

## Docker Image of Flask application from Dharaneedharan - 7376222AL124
-docker pull dharani22062004/flask-app
-docker run -d -p 7760:5000 dharani22062004/flask-app
Output : 
![Dharanee image](https://github.com/user-attachments/assets/8d727716-d86c-4e4a-b259-fa05775b1c20)
