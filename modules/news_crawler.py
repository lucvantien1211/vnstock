import pandas as pd 
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.common.exceptions import NoSuchElementException
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time
from datetime import datetime

from modules.utils import estimate_next_day

# Khởi tạo Chrome driver
def init_driver():
    options = webdriver.ChromeOptions()
    options.add_argument("--headless")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    driver = webdriver.Chrome(options=options)
    return driver


# Hàm thu thập dữ liệu tin tức từ CafeF cho 1 ticker trong 1 khoảng thời gian
def crawl_cafef_news(ticker, num_pages=5, interval=2):
    driver = init_driver()
    wait = WebDriverWait(driver, 20)
    base_url = f"https://cafef.vn/du-lieu/tin-doanh-nghiep/{ticker.lower()}/Event.chn"
    cutoff_date = estimate_next_day(datetime.now(), -interval)
    data = []
    crawling = True
    
    driver.get(base_url)
    print(f"Start scrawling {num_pages} pages from: {base_url}")
    
    for i in range(num_pages):
        print(f"--- Processing page {i+1} ---")

        try:
            # Đợi cho khung divEvents chứa danh sách tin xuất hiện
            wait.until(EC.presence_of_element_located((By.ID, "divEvents")))

            # Lấy tất cả các thẻ li bên trong ul của divEvents
            posts = driver.find_elements(By.XPATH, "//div[@id='divEvents']/ul/li")
            print(f"Found {len(posts)} posts.")

            for post in posts:
                try:
                    # Lấy thời gian từ thẻ span
                    time_text = post.find_element(By.TAG_NAME, "span").text.strip()
                    post_date_str = time_text.split(' ')[0]
                    post_date = datetime.strptime(post_date_str, '%d/%m/%Y')
                    
                    if post_date < cutoff_date:
                        crawling = False
                        break

                    # Lấy tiêu đề và link từ thẻ a
                    a_tag = post.find_element(By.TAG_NAME, "a")
                    full_title_text = a_tag.text.strip()
                    ticker, title_text = full_title_text.split(":")
                    title_text = title_text.strip()
                    link_url = a_tag.get_attribute("href")

                    if title_text:
                        data.append({
                            "date": post_date,
                            "ticker": ticker,
                            "title": title_text,
                            "URL": link_url
                        })
                except NoSuchElementException:
                    continue

            if not crawling:
                print("Reached cutoff date. Stopping crawl.")
                break
            
            # Nhấn nút chuyển trang (Nút "Sau" có ID 'aNext')
            try:
                next_button = driver.find_element(By.ID, "aNext")
                if "disabled" in next_button.get_attribute("class"):
                    break
                driver.execute_script("arguments[0].click();", next_button)
                time.sleep(3) # Đợi AJAX tải trang tiếp theo
            except:
                print("Page end or no next button.")
                break
            
        except NoSuchElementException:
            print("No posts found. Stopping.")
            break
        
    driver.quit()
    return pd.DataFrame(data)