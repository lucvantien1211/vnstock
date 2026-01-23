from sqlalchemy.orm import declarative_base

Base = declarative_base()

table_args = {
    'mysql_engine': 'InnoDB',
    'mysql_charset': 'utf8mb4',
    'mysql_collate': 'utf8mb4_general_ci',
    'schema': 'vnstock',
}