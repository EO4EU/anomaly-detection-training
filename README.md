![The EO4EU logo](./docs/eo4eu-logo.png)

Funded by the EU.

# anomaly-detection-training

This component receives, from a Kafka topic, either the location of the training dataset on the S3 bucket or current data instances that are encapsulated in the message itself. When a training dataset is received, it is first downloaded from the S3 bucket. Then, an unsuperviced anomaly detection algorithm is chosen to train a model. The trained model itself is then uploaded to a S3 bucket in a pickle format and its location is sent to the ``detection`` component. When a current data instance is received, it is appended to the current training dataset. 