# Каталог промышленных и энергетических датасетов (v6 Industrial)

Все перечисленные ниже видео уже добавлены в базу `nvidia_person_datasets_80_20.db` (таблица `video_datasets`, ID #11–#18) и скачиваются автоматически при выборе в веб-интерфейсе (через `yt-dlp`).

## 1. Видео опасных производственных и энергетических объектов (встроены в SQLite)
| # | Файл в БД | Выборка | Сцена / Опасные условия | Ссылка |
| :-: | :--- | :-: | :--- | :--- |
| 11 | `substation_arc_flash_cctv.mp4` | TRAIN | Стационарная CCTV-камера у открытого электрощита под напряжением (рабочие в критической близости) | https://www.youtube.com/watch?v=iqZ47FBw1YU |
| 12 | `substation_kub_technician.mp4` | TRAIN | Техник на действующей электроподстанции среди трансформаторов и распределительного оборудования | https://www.youtube.com/watch?v=8QOno_CCiSI |
| 13 | `substation_maintenance_ridealong.mp4` | TRAIN | Обслуживание высоковольтной электроподстанции и силового оборудования | https://www.youtube.com/watch?v=gYuNsEkR4c4 |
| 14 | `substation_hv_arc_inspection.mp4` | TRAIN | Высоковольтная подстанция: изоляторы, коммутационное оборудование и коронный разряд | https://www.youtube.com/watch?v=o8FYVbA2JIs |
| 15 | `factory_cctv_accidents_10.mp4` | TRAIN | Производственные инциденты со стационарных камер видеонаблюдения (цех / завод) | https://www.youtube.com/watch?v=m5UhpNp_RdI |
| 16 | `hv_arc_flash_top10.mp4` | TRAIN | 10 инцидентов с электрической дугой на высоковольтном оборудовании | https://www.youtube.com/watch?v=LEh6Z4dEFlg |
| 17 | `transformer_substation_fire.mp4` | VAL | Аварийная ситуация и возгорание на трансформаторной подстанции | https://www.youtube.com/watch?v=_Q6yqjFgkzI |
| 18 | `osha_trench_hazard_zone.mp4` | VAL | Опасная производственная зона с рабочим на строительно-ремонтном объекте (Oregon OSHA) | https://www.youtube.com/shorts/hE6Y4XuVfmo |

## 2. Открытые размеченные датасеты изображений для дообучения YOLO (встроены в `nvidia_hub_catalog`)
Если преподавателю нужны именно **большие размеченные датасеты картинок** для дообучения модели на энергетических и промышленных объектах, скачайте их в формате **YOLOv8** и сложите в `datasets/person_80_20/`:

1. **InspecSafe-V1 (GitHub)** — 5 013 сцен промышленной инспекции, включая **энергетические объекты (power facilities)**, нефтегазовые и металлургические площадки, с полигональной сегментацией и уровнями риска I–IV:
   https://github.com/liuzy0708/InspecSafe
2. **Danger Zone Dataset (Roboflow Universe)** — 6 052 изображения опасных зон и тяжелой техники на промплощадках:
   https://universe.roboflow.com/safety-monitoring-at-construction-site/danger-zone-puq72
3. **Construction-Hazard-Detection (Roboflow Universe)** — 6 689 изображений рабочих и опасных факторов на производственных площадках:
   https://universe.roboflow.com/object-detection-qn97p/construction-hazard-detection
4. **Forklift Safety Dataset (Roboflow Universe)** — опасные сближения рабочих и погрузчиков в цехах и на складах:
   https://universe.roboflow.com/forklift-xirdl/forklift-safety-owcnk/dataset/11
5. **Forklift Safety by IOSH Example (Roboflow Universe)** — дополнительный датасет безопасности погрузчиков и персонала:
   https://universe.roboflow.com/iosh-example/forklift-safety-pzloa
6. **Construction Site Safety CC BY 4.0 (Roboflow Universe)** — открытый датасет рабочих в промышленной зоне:
   https://universe.roboflow.com/mnms/construction-site-safety-qjtxw/dataset/2
7. **PPE Dataset for Workplace Safety (Roboflow Universe)** — датасет охраны труда на заводах и складах:
   https://universe.roboflow.com/siabar/ppe-dataset-for-workplace-safety
