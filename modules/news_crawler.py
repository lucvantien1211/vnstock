import os
import sys
import random
import requests
import pandas as pd 
from bs4 import BeautifulSoup
import time
from datetime import datetime, timedelta

from tqdm import tqdm
from modules.utils import estimate_next_day


# Hàm get thông minh để gửi yêu cầu HTTP với khả năng xử lý lỗi và retry
def smart_get(url, headers, max_retries=3):
    for i in range(max_retries):
        try:
            response = requests.get(url, headers=headers, timeout=15)
            
            # Status code 429: Too Many Requests (Bị chặn do gửi quá nhiều yêu cầu)
            if response.status_code == 429:
                print(
                    (
                        "\n! Warning: Status code 429 - Too Many Requests."
                        f"Attempt {i+1}/{max_retries}. Retrying after a delay of 60s..."
                    )
                )
                time.sleep(60)  # Nghỉ 60 giây trước khi thử lại
                continue
            
            # Status code 403: Forbidden (Bị chặn do nghi ngờ bot)
            if response.status_code == 403:
                print(
                    (
                        "\n! Danger: Status code 403 - Forbidden."
                        "It seems like our IP is blocked. Stop crawling immediately."
                    )
                )
                sys.exit(1)  # Dừng chương trình ngay lập tức
                
            if response.status_code == 200:
                return response
            
        except requests.exceptions.RequestException as e:
            print(f"\nNetwork Error: {e}. Retrying attempt {i+1}...")
            time.sleep(5)
            
    return None
                

# Hàm thu thập dữ liệu tin tức từ CafeF cho 1 ticker trong 1 khoảng thời gian
def crawl_cafef_news(ticker, cutoff_date_str='2022-01-01', max_pages=1000):
    # 1. Cấu hình Headers để giả lập trình duyệt (Tránh bị chặn)
    user_agents = [
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36',
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36',
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:109.0) Gecko/20100101 Firefox/114.0'
    ]
    headers = {
        'User-Agent': random.choice(user_agents) # Random agent để giảm khả năng bị chặn
    }
    
    # Tính ngày giới hạn
    cutoff_date = datetime.strptime(cutoff_date_str, '%Y-%m-%d')
    data = []
    stop_crawling = False
    
    print(f"Starting news crawler for: {ticker} in {max_pages} pages, cutoff date: {cutoff_date.date()}")

    for page in range(1, max_pages + 1):
        if stop_crawling:
            break
            
        print(f"--- Processing page {page} ---")
        
        # 2. URL API của CafeF (Lấy dữ liệu trực tiếp, không cần load cả trang web)
        # Type=2 thường là tin doanh nghiệp/sự kiện
        url = f"https://s.cafef.vn/Ajax/Events_RelatedNews_New.aspx?symbol={ticker}&floorID=0&configID=0&PageIndex={page}&PageSize=20&Type=2"
        
        try:
            response = smart_get(url, headers)
            if response is None:
                print(f"Failed to retrieve data for page {page}. Skipping to next page.")
                continue
            
            # CafeF API trả về một đoạn HTML chứa danh sách các thẻ <li>
            soup = BeautifulSoup(response.content, 'html.parser')
            posts = soup.find_all('li')
            
            if not posts:
                print("No more articles found.")
                break
                
            print(f"Found {len(posts)} articles.")

            n_post_added = 0
            for post in posts:
                try:
                    # 3. Phân tích HTML để lấy ngày tháng, tiêu đề và link
                    # Lấy ngày tháng (thường nằm trong thẻ span class='time' hoặc thẻ span đầu tiên)
                    time_span = post.find("span", class_="time")
                    if not time_span:
                        time_span = post.find("span") # Fallback
                    
                    if time_span:
                        time_text = time_span.get_text(strip=True)
                        # Xử lý chuỗi ngày: "12/02/2026 08:30" -> lấy "12/02/2026"
                        post_date_str = time_text.split(' ')[0]
                        post_date = datetime.strptime(post_date_str, '%d/%m/%Y')
                        
                        # Kiểm tra ngày giới hạn
                        if post_date < cutoff_date:
                            print(f"Reached cutoff date ({post_date.date()}). Stopping.")
                            stop_crawling = True
                            break
                    else:
                        continue # Không có ngày thì bỏ qua

                    # Lấy Tiêu đề và Link
                    a_tag = post.find("a")
                    if a_tag:
                        full_title_text = a_tag.get_text(strip=True)
                        link_url = a_tag.get('href')
                        
                        # Xử lý đường dẫn tương đối
                        if link_url and not link_url.startswith('http'):
                            link_url = "https://cafef.vn" + link_url

                        # Tách Ticker ra khỏi Title (Ví dụ: "CTG: Doanh thu tăng...")
                        # Thêm try-except vì có thể title không có dấu ":"
                        try:
                            if ":" in full_title_text:
                                extracted_ticker, title_text = full_title_text.split(":", 1)
                                if extracted_ticker.strip() != ticker:
                                    print(
                                        (
                                            f"Warning: Extracted ticker '{extracted_ticker.strip()}'"
                                            f"does not match expected ticker '{ticker}'. Using expected ticker."
                                        )
                                    )
                                    extracted_ticker = ticker
                                    title_text = full_title_text
                                else:
                                    title_text = title_text.strip()
                            else:
                                extracted_ticker = ticker
                                title_text = full_title_text
                        except ValueError:
                            extracted_ticker = ticker
                            title_text = full_title_text

                        data.append({
                            "date": post_date,
                            "ticker": extracted_ticker.strip(),
                            "title": title_text,
                            "URL": link_url
                        })
                        n_post_added += 1
                        
                except Exception as e:
                    print(f"Error parsing an article: {e}")
                    continue
            
            print(f"Added {n_post_added} articles from page {page}")
            
            # Nghỉ nhẹ 1 chút để tránh spam server
            time.sleep(random.uniform(0.5, 1.5))
            
        except requests.exceptions.RequestException as e:
            print(f"Network error: {e}")
            time.sleep(5)
            break
            
    return pd.DataFrame(data)


# Hàm thu thập dữ liệu cho hàng loạt ticker (bulk crawler)
def run_bulk_crawler(ticker_list, cutoff_date_str="2022-01-01", save_dir="./stock_data/raw/finance_news"):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    for i, ticker in enumerate(ticker_list):
        save_path = f"{save_dir}/{ticker}.csv"
        
        # Bỏ qua nếu đã crawl rồi (cho phép resume)
        if os.path.exists(save_path):
            print(f"[{i+1}/{len(ticker_list)}] Historical news data for {ticker} has already existed. Skipping.")
            continue
        
        print(f"\n[{i+1}/{len(ticker_list)}] Start processing ticker: {ticker}")
        df_news = crawl_cafef_news(ticker, cutoff_date_str=cutoff_date_str, max_pages=150)
        
        if not df_news.empty:
            df_news.to_csv(save_path, index=False, encoding='utf-8-sig')
            print(f"    => Save {len(df_news)} articles to {save_path}")
        else:
            print(f"    => No news data for {ticker} or error occurred.")
            
        # Nghỉ dài giữa các mã để đánh lừa hệ thống chống bot
        sleep_time = random.uniform(2, 5)
        print(f"    -> Sleep for {sleep_time:.2f}s before moving to next ticker...")
        time.sleep(sleep_time)
        
        
# Hàm thu thập nội dung chi tiết của một bài báo từ URL (dùng để crawl nội dung sau khi đã có danh sách URL)
def crawl_url_contents(url, headers):
    response = smart_get(url, headers)
    
    if response is None:
        print(f"\nFailed to retrieve content for url: {url}.")
        return None
        
    soup = BeautifulSoup(response.content, 'html.parser')
    content_type = "pdf" if soup.find('div', class_="w640 fr clear") is None else "normal"
    
    if content_type == "pdf":
        content_div = soup.find('div', id='content')
        if content_div is None:
            print(f"\nPDF content div not found for url: {url}.")
            return None
        text = ".".join([p.get_text(strip=True) for p in content_div.find_all('p') if p.get_text(strip=True) and p.get('id') != 'pSignature'])
    else:
        norm_all_contents = soup.find_all('div', class_="w640 fr clear")[0]
        norm_sapo = norm_all_contents.find("h2", class_="sapo").get_text(strip=True)
        norm_contents = norm_all_contents.find('div', class_='contentdetail')
        text = norm_sapo + " " + " ".join([p.get_text(strip=True) for p in norm_contents.find_all('p')])
    
    return text


# Hàm thu thập nội dung chi tiết cho hàng loạt URL (dùng sau khi đã có danh sách URL)
def run_bulk_content_crawler(df_news_dir, ticker_list, save_dir="./stock_data/raw/news_content"):
    
    user_agents = [
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36',
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36',
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:109.0) Gecko/20100101 Firefox/114.0'
    ]
    
    for ticker in ticker_list:
        print(f"\nProcessing content crawling for ticker: {ticker}")
        news_path = f"{df_news_dir}/{ticker}.csv"
        save_path = f"{save_dir}/{ticker}_content.csv"
        
        if not os.path.exists(news_path):
            print(f"\nNews CSV for {ticker} not found at {news_path}. Skipping content crawling for this ticker.")
            continue
        
        if os.path.exists(save_path):
            print(f"\nContent CSV for {ticker} already exists at {save_path}. Skipping.")
            continue
        
        print(f"\nStart crawling contents for ticker: {ticker}")
        df_news = pd.read_csv(news_path)
        total_urls = len(df_news)
        
        if 'content' not in df_news.columns:
            df_news['content'] = None
        
        for index, row in tqdm(df_news.iterrows(), total=total_urls, desc="Crawling contents"):
            if (index+1) % 50 == 0:
                print(f"\nCrawling index {index+1} - URL: {row['URL']}")
            headers = {
                'User-Agent': random.choice(user_agents) # Random agent để giảm khả năng bị chặn
            }
            if pd.isna(row['content']) or row['content'] == "":
                url = row['URL']
                
                # Gọi hàm crawl của bạn
                content = crawl_url_contents(url, headers)
                
                # Cập nhật trực tiếp vào DataFrame
                df_news.loc[index, 'content'] = content
                
                # Delay ngẫu nhiên để "tàng hình" trước WAF
                time.sleep(random.uniform(1.5, 3.0))
                
        # Lưu kết quả sau khi đã crawl xong nội dung
        df_news.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f"Saved content data for {ticker} to {save_path}")
        
        time.sleep(random.uniform(10, 20))