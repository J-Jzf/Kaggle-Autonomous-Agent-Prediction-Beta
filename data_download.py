# The following code will only execute
# successfully when compression is complete

import kagglehub

# export KAGGLE_API_TOKEN=KGAT_51972411594693fb8bb11e150cea2cf4

kagglehub.login()

# Download latest version
path = kagglehub.competition_download('autonomous-agent-prediction-beta')

print("Path to competition files:", path)