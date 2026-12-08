# auto-labeling-api
auto-labeling-api for data extraction from Hanyang University

## 1. Settings
Two virtual environments are required.
- bigdata
- bigdata_clrnet

###
    cd fastapi-model-serving

### bigdata

Create virtual environment.

    conda create -n bigdata python=3.10

Install torch and libraries.

    conda activate bigdata
    pip install torch==2.2.1 torchvision==0.17.1 torchaudio==2.2.1 --index-url https://download.pytorch.org/whl/cu121
    pip install uvicorn[standard]
    pip install fastapi[all]
    pip install streamlit
    pip install ultralytics
    pip install --upgrade efficientnet-pytorch
    pip install -U requests_toolbelt
    pip install "numpy<2"

### bigdata_clrnet

Create virtual environment.

    conda create -n bigdata_clrnet python=3.10

Install torch and libraries.

    cd LaneDetection
    conda activate bigdata_clrnet
    pip install torch==2.2.1 torchvision==0.17.1 torchaudio==2.2.1 --index-url https://download.pytorch.org/whl/cu121
    pip install uvicorn[standard]
    pip install fastapi[all]
    pip install -r requirements.txt
    python -m pip install -e . --no-build-isolation
    python setup.py build develop
    pip uninstall -y shapely
    pip install --no-cache-dir "shapely>=2.0.2"
    pip install "numpy<2"

### weights

Download weights file from the link below

    https://drive.google.com/file/d/1LqoJkPCQoggO3nmSdK6_e-VkEUgiF1rh/view?usp=drive_link

Extract file

    unzip weights.zip

You will find the following two folders after extraction
    
    fastapi
      └─ weights
      └─ yolo11x_finetuned_kitti_nusc_1280_vis40_ep20.pt
    LaneDetection
      └─ weights
Then, move folders (name: weights) below to the specified directions

    fastapi                                                 -->    auto-labeling-api
      └─ weights                                                    ├─ fastapi-model-serving
      └─ yolo11x_finetuned_kitti_nusc_1280_vis40_ep20.pt                ├─ fastapi
                                                                            ├─ weights
                                                                            └─ yolo11x_finetuned_kitti_nusc_1280_vis40_ep20.pt
    
    LaneDetection                                           -->    auto-labeling-api
      └─ weights                                                    ├─ fastapi-model-serving
                                                                        ├─ LaneDetection
                                                                            ├─ weights


## 2. Run

Terminal 1

    conda activate bigdata
    cd fastapi
    uvicorn server:app --host 0.0.0.0 --port 8000
    (Now not use)(when use gpt) PYTHONNOUSERSITE=1 python -m uvicorn server:app --host 0.0.0.0 --port 8000

Terminal 2

    conda activate bigdata_clrnet
    cd LaneDetection
    uvicorn server:app --host 0.0.0.0 --port 8001
    (Now not use)(when use gpt) PYTHONNOUSERSITE=1 python -m uvicorn server:app --host 0.0.0.0 --port 8001

Terminal 3

    conda activate bigdata
    cd streamlit
    streamlit run ui.py
    (Now not use)(when use gpt) PYTHONNOUSERSITE=1 python -m streamlit run ui.py

## License

This project is licensed under the GNU Affero General Public License v3.0 (AGPL-3.0). See [LICENSE](LICENSE).
Third-party code included in this repository (CLRNet, OpenAI CLIP, the original FastAPI/Streamlit template) keeps its own license; see [NOTICE](NOTICE).

To check the licenses of the packages the servers actually use (including their dependencies), run the license inventory with the Python of each runtime environment. It reads only installed package metadata and exits with 1 if a strong-copyleft package other than Ultralytics is found:

    cd fastapi-model-serving
    python tools/license_inventory.py --entry fastapi/server.py --entry streamlit/ui.py --md licenses_server_ui.md
    python tools/license_inventory.py --entry LaneDetection/server.py --md licenses_lane.md   # lane server environment
