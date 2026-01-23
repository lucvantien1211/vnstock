import os
import sys
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
# import backend.configs.database_cfg as cfgs

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), os.pardir, ".env"))

# db_config = cfgs.mysql
db_config = {
    "host": os.getenv("MYSQL_HOST", "localhost"),
    "port": int(os.getenv("MYSQL_PORT", 3306)),
    "user": os.getenv("MYSQL_USER", "root"),
    "password": os.getenv("MYSQL_PASSWORD", "password"),
    "database": os.getenv("MYSQL_DATABASE", "your_db"),
    "enable_query_logger": os.getenv("MYSQL_ENABLE_QUERY_LOGGER", "true").lower() == "true"
}

# Cấu hình connection string
DATABASE_URL = (
    f"mysql+pymysql://{db_config['user']}:{db_config['password']}@"
    f"{db_config['host']}:{db_config['port']}/{db_config['database']}"
)

# Tạo engine
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=3600,
    echo=db_config.get("enable_query_logger", False),
    connect_args = {
        "connect_timeout": int(os.getenv("MYSQL_CONNECT_TIMEOUT", 60)),
        "read_timeout": int(os.getenv("MYSQL_READ_TIMEOUT", 60)),
        "write_timeout": int(os.getenv("MYSQL_WRITE_TIMEOUT", 60)),
    },
    pool_timeout=60
)

# Tạo session
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)