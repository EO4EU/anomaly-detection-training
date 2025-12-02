import logging
import os
import json
import pickle
from pathlib import Path
from src.configs import config
from src.machine_learning import my_ml
from src.comms.kafka_consumer import KafkaConsumer
from src.comms.kafka_producer import KafkaProducer
from src.comms.configurations import CONFIG_KAFKA_CONSUMER
from src.comms.configurations import CONFIG_KAFKA_PRODUCER
import json
import zlib
import pandas as pd

from src.s3_storage.s3 import s3_driver
from pathlib import Path

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

target = config.PROMETHEUS_URL
producer = KafkaProducer(config.WRITING_KAFKA, CONFIG_KAFKA_PRODUCER)
algorithm = os.getenv('ALGORITHM')
parameters = json.loads(os.getenv('PARAMETERS'))
model = None
training_dataset = None
collected_data = []
max_collected = 288  # samples per 24 hours

def create_msg(namespace:str, name:str, mode:int, data:str='', s3_location:str=''):
    """
    Create the message that will be sent to Kafka
    """
    msg = {
        'source': config.SOURCE,
        'namespace': namespace,
        'name': name,
        'mode': mode,
        'data': data,
        's3_location': s3_location
    }
    msg_str = json.dumps(msg).encode('utf-8')
    return zlib.compress(msg_str)

def msg_processing(msg:bytes):
    try:
        msg_dict = json.loads(zlib.decompress(msg).decode('utf-8'))
        logger.info(msg_dict)
    except Exception as e:
        logger.error(f'Reading kafka message: {e}')

    global model, training_dataset, collected_data

    if msg_dict['mode'] == 1:
        try:
            # download dataset from s3
            s3_location = msg_dict['s3_location']
            training_dataset = s3_location             # to be used later
            dir = str(Path(s3_location).parent)
            s3_driver.download(Path(s3_location), Path(s3_location))  
            logger.info(f'Downloaded dataset from s3 bucket: {s3_location}')

            # train model
            if algorithm == 'IF':
                model = my_ml.train_IF(s3_location, parameters, is_file=True)
                path = os.path.join(dir, f'model.pkl')
            else:
                pass

            # save model as a pickle locally
            try:
                with open(path, 'wb') as file:
                    pickle.dump(model, file)
                logger.debug(f'Model saved to {path}')
            except Exception as e:
                logger.warning(f'Did not manage to save model to {path}: {e}')

            # upload pickle to s3 bucket and send message to next component
            s3_location = path
            s3_driver.upload(Path(path), Path(s3_location))
            logger.info(f'Uploaded dataset to s3 bucket: {s3_location}')
            namespace, name = msg_dict['namespace'], msg_dict['name']
            msg = create_msg(namespace=namespace, name=name, mode=1, s3_location=s3_location)
            producer.send_message(config.SOURCE, msg)
            collected_data = [] # reset it since the training dataset changed
        except Exception as e:
            logger.error(e)
            return

    elif msg_dict['mode'] == 2:
        collected_data.append(json.loads(msg_dict['data']))
        if len(collected_data) == max_collected:
            s3_driver.download(Path(training_dataset), Path(training_dataset)) 
            pd.DataFrame(collected_data).to_csv(Path(training_dataset), mode="a", index=False, header=False)
            s3_driver.upload(Path(training_dataset), Path(training_dataset))
            logger.info(f'Appended new training dataset: {training_dataset}')
            collected_data = []  # reset it

def run():
    current_directory = os.getcwd()
    logger.info(f"The current working directory is: {current_directory}")
    logger.info(config.SOURCE)
    logger.info(f'Prometheus URL: {config.PROMETHEUS_URL}')

    consumer = KafkaConsumer(
        [config.READING_KAFKA],
        CONFIG_KAFKA_CONSUMER,
        msg_processing,
    )
    consumer.consume()

if __name__ == "__main__":
    run()

