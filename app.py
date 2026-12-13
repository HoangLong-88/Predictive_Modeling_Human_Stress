"""Run the UI with `python app.py`. Training and analysis run separately."""
from web import create_app

app = create_app()

if __name__ == '__main__':
    app.run()
