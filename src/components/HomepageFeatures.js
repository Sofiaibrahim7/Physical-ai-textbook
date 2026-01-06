import React from 'react';
import clsx from 'clsx';
import Link from '@docusaurus/Link';
import styles from './HomepageFeatures.module.css';

const FeatureList = [
  {
    title: 'Master Physical AI',
    imageUrl: '/img/physical-ai/embodied-intelligence.jpg',
    description: (
      <>
        Build a strong foundation in Physical AI and embodied intelligence. Learn how AI systems sense, understand, and act in the real world using ROS 2, sensors, and humanoid control architectures.
      </>
    ),
  },
  {
    title: 'Simulate Humanoids in 3D Worlds',
    imageUrl: '/img/physical-ai/humanoid-robot.jpg',
    description: (
      <>
        Create high-fidelity digital twins using Gazebo and Unity. Simulate physics, collisions, LiDAR, depth cameras, and IMU sensors to test robots in realistic environments before deployment.
      </>
    ),
  },
  {
    title: 'Build Intelligent Robot Brains',
    imageUrl: '/img/physical-ai/ros2-architecture.jpg',
    description: (
      <>
        Integrate advanced AI using NVIDIA Isaac, VSLAM, and navigation systems. Combine Vision-Language-Action models with ROS 2 to enable natural language commands, perception, and autonomous decision-making.
      </>
    ),
  },
];

function Feature({imageUrl, title, description}) {
  return (
    <div className={clsx('col col--4')}>
      <div className="text--center">
        {imageUrl && (
          <img
            className={styles.featureImage}
            src={imageUrl}
            alt={title}
            style={{maxWidth: '100%', height: '200px', objectFit: 'cover', borderRadius: '8px'}}
          />
        )}
      </div>
      <div className="text--center padding-horiz--md">
        <h3>{title}</h3>
        <p>{description}</p>
      </div>
    </div>
  );
}

export default function HomepageFeatures() {
  return (
    <section className={styles.features}>
      <div className="container">
        <div className="row">
          {FeatureList.map((props, idx) => (
            <Feature key={idx} {...props} />
          ))}
        </div>
      </div>
    </section>
  );
}