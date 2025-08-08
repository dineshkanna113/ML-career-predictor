#!/usr/bin/env python3
"""
Simple script to run the AI Career Predictor application
"""
import os
import sys
import subprocess
import time

def main():
    """Run the AI Career Predictor application"""
    print("🚀 Starting AI Career Predictor...")
    
    # Check if required directories exist
    required_dirs = ['logs', 'uploads', 'data', 'model']
    for dir_name in required_dirs:
        if not os.path.exists(dir_name):
            os.makedirs(dir_name)
            print(f"✅ Created directory: {dir_name}")
    
    # Check if data files exist
    if not os.path.exists('data/linkedin_jobs.csv') or os.path.getsize('data/linkedin_jobs.csv') == 0:
        print("⚠️  Sample data not found. Creating sample data...")
        # Create sample data
        sample_data = '''job_title,company,location,salary_info,experience_level,remote_work,job_category,skills,description
Software Engineer,Google,Mountain View CA,"(120000, 180000)",mid-level,hybrid,Technology,"Python, JavaScript, React, AWS, Docker","We are looking for a talented software engineer to join our team. Experience with modern web technologies and cloud platforms required."
Data Scientist,Microsoft,Seattle WA,"(110000, 160000)",senior,remote,Data Science,"Python, SQL, Machine Learning, TensorFlow, Pandas","Join our data science team to build predictive models and analyze large datasets. Strong background in statistics and ML required."
Product Manager,Apple,Cupertino CA,"(130000, 190000)",mid-level,on-site,Product Management,"Product Strategy, User Research, Agile, SQL, Analytics","Lead product development initiatives and work with cross-functional teams to deliver exceptional user experiences."
DevOps Engineer,Amazon,Seattle WA,"(100000, 150000)",mid-level,hybrid,Technology,"AWS, Docker, Kubernetes, Jenkins, Python","Build and maintain cloud infrastructure. Experience with CI/CD pipelines and automation required."
UX Designer,Facebook,Menlo Park CA,"(90000, 140000)",junior,remote,Design,"Figma, Adobe Creative Suite, User Research, Prototyping","Create intuitive user interfaces and conduct user research to improve product usability."
Machine Learning Engineer,Netflix,Los Gatos CA,"(140000, 200000)",senior,hybrid,Data Science,"Python, TensorFlow, PyTorch, AWS, Docker","Develop ML models for content recommendation and personalization. Strong background in deep learning required."
Frontend Developer,Twitter,San Francisco CA,"(95000, 140000)",mid-level,remote,Technology,"JavaScript, React, TypeScript, CSS, HTML","Build responsive web applications and optimize user experience. Experience with modern frontend frameworks required."
Backend Developer,Uber,San Francisco CA,"(110000, 160000)",senior,hybrid,Technology,"Java, Spring Boot, PostgreSQL, Redis, Docker","Develop scalable backend services and APIs. Experience with microservices architecture required."
Data Analyst,Salesforce,San Francisco CA,"(80000, 120000)",junior,remote,Data Science,"SQL, Python, Tableau, Excel, Statistics","Analyze business data and create reports to drive decision making. Strong analytical skills required."
Cloud Architect,Oracle,Austin TX,"(130000, 180000)",senior,hybrid,Technology,"AWS, Azure, GCP, Terraform, Kubernetes","Design and implement cloud infrastructure solutions. Experience with multi-cloud environments required."'''
        
        with open('data/linkedin_jobs.csv', 'w') as f:
            f.write(sample_data)
        print("✅ Created sample job data")
    
    if not os.path.exists('data/skills_mapping.json') or os.path.getsize('data/skills_mapping.json') == 0:
        print("⚠️  Skills mapping not found. Creating skills mapping...")
        skills_mapping = '''{
  "Programming Languages": [
    "Python", "JavaScript", "Java", "C++", "C#", "Go", "Rust", "TypeScript", "PHP", "Ruby", "Swift", "Kotlin", "Scala"
  ],
  "Web Technologies": [
    "HTML", "CSS", "React", "Angular", "Vue.js", "Node.js", "Express.js", "Django", "Flask", "Spring Boot", "ASP.NET"
  ],
  "Cloud Platforms": [
    "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Terraform", "Jenkins", "GitLab CI", "GitHub Actions"
  ],
  "Databases": [
    "SQL", "PostgreSQL", "MySQL", "MongoDB", "Redis", "Cassandra", "DynamoDB", "Oracle", "SQL Server"
  ],
  "Machine Learning": [
    "Machine Learning", "Deep Learning", "TensorFlow", "PyTorch", "Scikit-learn", "Pandas", "NumPy", "Matplotlib", "Seaborn"
  ],
  "Data Science": [
    "Statistics", "Data Analysis", "Data Visualization", "Tableau", "Power BI", "Jupyter", "R", "SAS", "SPSS"
  ],
  "DevOps": [
    "CI/CD", "Infrastructure as Code", "Monitoring", "Logging", "Security", "Networking", "Linux", "Shell Scripting"
  ],
  "Design Tools": [
    "Figma", "Adobe Creative Suite", "Sketch", "InVision", "Adobe XD", "Prototyping", "User Research"
  ],
  "Project Management": [
    "Agile", "Scrum", "Kanban", "JIRA", "Confluence", "Product Strategy", "User Research", "Analytics"
  ],
  "Soft Skills": [
    "Leadership", "Communication", "Problem Solving", "Team Collaboration", "Time Management", "Critical Thinking"
  ]
}'''
        
        with open('data/skills_mapping.json', 'w') as f:
            f.write(skills_mapping)
        print("✅ Created skills mapping")
    
    # Check if models exist, if not train them
    if not os.path.exists('model/preprocessor.pkl'):
        print("⚠️  Models not found. Training models...")
        try:
            result = subprocess.run([sys.executable, 'train_models.py'], 
                                  capture_output=True, text=True, timeout=60)
            if result.returncode == 0:
                print("✅ Models trained successfully")
            else:
                print("⚠️  Model training had issues, but continuing...")
                print(result.stderr)
        except subprocess.TimeoutExpired:
            print("⚠️  Model training timed out, but continuing...")
        except Exception as e:
            print(f"⚠️  Model training failed: {e}, but continuing...")
    
    # Start the application
    print("🌐 Starting Flask application...")
    print("📱 Open your browser and go to: http://localhost:5000")
    print("🔧 API endpoints available at: http://localhost:5000/api/")
    print("💡 Press Ctrl+C to stop the application")
    print("-" * 50)
    
    try:
        # Import and run the app
        from app_production import app
        app.run(host='0.0.0.0', port=5000, debug=False)
    except KeyboardInterrupt:
        print("\n👋 Application stopped by user")
    except Exception as e:
        print(f"❌ Error starting application: {e}")
        print("💡 Try running: python app_production.py")

if __name__ == "__main__":
    main()
