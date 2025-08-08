import requests
import pandas as pd
import json
import time
import random
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
import re
from datetime import datetime
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LinkedInJobScraper:
    def __init__(self, headless=True):
        """Initialize the LinkedIn job scraper."""
        self.chrome_options = Options()
        if headless:
            self.chrome_options.add_argument("--headless")
        self.chrome_options.add_argument("--no-sandbox")
        self.chrome_options.add_argument("--disable-dev-shm-usage")
        self.chrome_options.add_argument("--disable-gpu")
        self.chrome_options.add_argument("--window-size=1920,1080")
        
        self.driver = None
        self.jobs_data = []
        
    def start_driver(self):
        """Start the Chrome WebDriver."""
        try:
            self.driver = webdriver.Chrome(options=self.chrome_options)
            logger.info("WebDriver started successfully")
        except Exception as e:
            logger.error(f"Failed to start WebDriver: {e}")
            raise
    
    def close_driver(self):
        """Close the WebDriver."""
        if self.driver:
            self.driver.quit()
            logger.info("WebDriver closed")
    
    def extract_skills_from_text(self, text):
        """Extract skills from job description text."""
        # Common tech skills and keywords
        skills_keywords = [
            'python', 'java', 'javascript', 'react', 'angular', 'vue', 'node.js',
            'sql', 'mongodb', 'postgresql', 'mysql', 'aws', 'azure', 'gcp',
            'docker', 'kubernetes', 'git', 'jenkins', 'agile', 'scrum',
            'machine learning', 'ai', 'artificial intelligence', 'data science',
            'pandas', 'numpy', 'scikit-learn', 'tensorflow', 'pytorch',
            'html', 'css', 'bootstrap', 'jquery', 'php', 'c++', 'c#',
            'ruby', 'go', 'rust', 'swift', 'kotlin', 'scala', 'r',
            'tableau', 'power bi', 'excel', 'spark', 'hadoop', 'kafka',
            'redis', 'elasticsearch', 'graphql', 'rest api', 'microservices'
        ]
        
        found_skills = []
        text_lower = text.lower()
        
        for skill in skills_keywords:
            if skill in text_lower:
                found_skills.append(skill)
        
        return found_skills
    
    def extract_salary_info(self, text):
        """Extract salary information from job description."""
        salary_patterns = [
            r'\$(\d{1,3}(?:,\d{3})*(?:-\d{1,3}(?:,\d{3})*)?)\s*(?:to|-)?\s*\$?(\d{1,3}(?:,\d{3})*)?\s*(?:k|K|thousand|per year|annually)',
            r'(\d{1,3}(?:,\d{3})*(?:-\d{1,3}(?:,\d{3})*)?)\s*(?:k|K|thousand)\s*(?:to|-)?\s*(\d{1,3}(?:,\d{3})*)?\s*(?:k|K|thousand)',
            r'\$(\d{1,3}(?:,\d{3})*)\s*(?:to|-)?\s*\$?(\d{1,3}(?:,\d{3})*)\s*(?:per hour|hourly)',
        ]
        
        for pattern in salary_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                return matches[0]
        return None
    
    def scrape_job_details(self, job_url):
        """Scrape detailed information from a job posting."""
        try:
            self.driver.get(job_url)
            time.sleep(random.uniform(2, 4))
            
            # Wait for job description to load
            WebDriverWait(self.driver, 10).until(
                EC.presence_of_element_located((By.CLASS_NAME, "job-description"))
            )
            
            # Extract job title
            try:
                job_title = self.driver.find_element(By.CSS_SELECTOR, "h1").text
            except:
                job_title = "Unknown"
            
            # Extract company name
            try:
                company = self.driver.find_element(By.CSS_SELECTOR, ".job-details-jobs-unified-top-card__company-name").text
            except:
                company = "Unknown"
            
            # Extract location
            try:
                location = self.driver.find_element(By.CSS_SELECTOR, ".job-details-jobs-unified-top-card__bullet").text
            except:
                location = "Unknown"
            
            # Extract job description
            try:
                description = self.driver.find_element(By.CLASS_NAME, "job-description").text
            except:
                description = ""
            
            # Extract skills from description
            skills = self.extract_skills_from_text(description)
            
            # Extract salary information
            salary_info = self.extract_salary_info(description)
            
            # Determine experience level based on keywords
            experience_level = "Entry"
            if any(word in description.lower() for word in ["senior", "lead", "principal", "manager", "director"]):
                experience_level = "Senior"
            elif any(word in description.lower() for word in ["mid", "intermediate", "3+ years", "5+ years"]):
                experience_level = "Mid"
            
            # Determine job category
            job_category = "Other"
            if any(word in description.lower() for word in ["software", "developer", "programmer", "coding"]):
                job_category = "Software Development"
            elif any(word in description.lower() for word in ["data", "analytics", "science"]):
                job_category = "Data Science"
            elif any(word in description.lower() for word in ["machine learning", "ai", "artificial intelligence"]):
                job_category = "AI/ML"
            elif any(word in description.lower() for word in ["devops", "infrastructure", "cloud"]):
                job_category = "DevOps"
            
            return {
                'job_title': job_title,
                'company': company,
                'location': location,
                'description': description,
                'skills': skills,
                'salary_info': salary_info,
                'experience_level': experience_level,
                'job_category': job_category,
                'url': job_url,
                'scraped_date': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error scraping job details from {job_url}: {e}")
            return None
    
    def search_jobs(self, keywords, location="United States", num_pages=5):
        """Search for jobs on LinkedIn."""
        base_url = "https://www.linkedin.com/jobs/search"
        
        for page in range(num_pages):
            try:
                # Construct search URL
                search_url = f"{base_url}?keywords={keywords.replace(' ', '%20')}&location={location.replace(' ', '%20')}&start={page * 25}"
                
                self.driver.get(search_url)
                time.sleep(random.uniform(3, 5))
                
                # Wait for job listings to load
                WebDriverWait(self.driver, 10).until(
                    EC.presence_of_element_located((By.CLASS_NAME, "job-search-card"))
                )
                
                # Get job links
                job_cards = self.driver.find_elements(By.CLASS_NAME, "job-search-card")
                
                for card in job_cards[:10]:  # Limit to 10 jobs per page
                    try:
                        job_link = card.find_element(By.CSS_SELECTOR, "a").get_attribute("href")
                        if job_link and job_link not in [job['url'] for job in self.jobs_data]:
                            job_details = self.scrape_job_details(job_link)
                            if job_details:
                                self.jobs_data.append(job_details)
                                logger.info(f"Scraped job: {job_details['job_title']} at {job_details['company']}")
                            
                            # Random delay between requests
                            time.sleep(random.uniform(1, 3))
                    
                    except Exception as e:
                        logger.error(f"Error processing job card: {e}")
                        continue
                
                logger.info(f"Completed page {page + 1}/{num_pages}")
                
            except Exception as e:
                logger.error(f"Error on page {page + 1}: {e}")
                continue
    
    def save_data(self, filename="linkedin_jobs.csv"):
        """Save scraped data to CSV file."""
        if self.jobs_data:
            df = pd.DataFrame(self.jobs_data)
            df.to_csv(f"data/{filename}", index=False)
            logger.info(f"Saved {len(self.jobs_data)} jobs to data/{filename}")
        else:
            logger.warning("No data to save")
    
    def run_scraper(self, keywords_list, location="United States", num_pages=3):
        """Run the complete scraping process."""
        try:
            self.start_driver()
            
            for keywords in keywords_list:
                logger.info(f"Searching for jobs with keywords: {keywords}")
                self.search_jobs(keywords, location, num_pages)
                time.sleep(random.uniform(5, 10))  # Delay between searches
            
            self.save_data()
            
        except Exception as e:
            logger.error(f"Error during scraping: {e}")
        finally:
            self.close_driver()

def main():
    """Main function to run the scraper."""
    # Keywords to search for
    keywords_list = [
        "software engineer",
        "data scientist", 
        "machine learning engineer",
        "devops engineer",
        "product manager",
        "data analyst",
        "frontend developer",
        "backend developer",
        "full stack developer",
        "ai engineer"
    ]
    
    # Initialize and run scraper
    scraper = LinkedInJobScraper(headless=True)
    scraper.run_scraper(keywords_list, location="United States", num_pages=2)

if __name__ == "__main__":
    main()
