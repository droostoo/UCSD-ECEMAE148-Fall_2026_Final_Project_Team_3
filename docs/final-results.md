# Final Presentation





## Objective and Reflection

Our goal for this project was to create an autonomous emergency response robot that can navigate to a given location on Warren mall, while avoiding terrain obstacles.



| Must-Have | Acomplished | Notes | Image |
|---|---|---|---|
| Navigation | ✔ | We were originally thinking of using GPS coordinates but ultimatly ended up with a UI-friendly map where you can just click where you want the robot to go. A path will be charted automatically. | <img src="imgs/foxglove.png" alt="" width="80%"> |
| Status Updates | ✔ | Updates are published and printed to the terminal. We have updates for the map loading, when the robot is ready to drive, and when an obstacle is detected. | <img src="imgs/status-snip.png" alt="" width="80%"> |
| Terrain Identification | ✔ | The model was able to identify, pavement, grass, and foliage using the OAK-D camera. Unfortunatly the PI didn't have enough cpu to capture updates live as we were driving, but we were able to map the entire quad. | <img src="imgs/terrain_map.png" alt="" width="80%"> |
| LLM assist in route selection | ✔ | We ended up using NAV2 for the path finding. Instead, we used LLMs for project documentation, planning, and troubleshooting support. Our agents would summarize changes made to the repo and keep track of what our next step would be. | <img src="imgs/LLM.png" alt="" width="80%"> |

#

![](imgs/s1.png)
![](imgs/s2.png)
![](imgs/s3.png)
![](imgs/s4.png)
![](imgs/s5.png)
![](imgs/s6.png)
![](imgs/s7.png)
![](imgs/s8.png)
![](imgs/s9.png)
![](imgs/s10.png)
![](imgs/s11.png)
![](imgs/s12.png)


#


![](imgs/m1.png)
![](imgs/m2.png)
![](imgs/m3.png)
![](imgs/m4.png)
![](imgs/m5.png)
![](imgs/m6.png)
![](imgs/m7.png)
![](imgs/m8.png)
![](imgs/m9.png)
![](imgs/m10.png)


### Map Layers

![](imgs/t1.png)
![](imgs/t2.jpg)
![](imgs/t3.jpg)
![](imgs/t4.jpg)
![](imgs/depth_array.png)

| Nice-to-Have | Acomplished | Notes |
|---|---|---|
| Optimize response time | ✔ | Currently, the robot will take the shortest path. We also increased the speed to the maximum we felt it could perform at safely. | 
| Camera Arm | | This would still be a nice addition we would add on if we had more time. |

#

## Challenges we faced along the way

- We couldn't use RTK corrections from the GPS
- Our Pi didn't have enough CPU to implement the visulizer 

#### This is where we started:


|<img src="imgs/chassis.jpg" alt="" width="35%"> |  <img src="imgs/wood_plate.jpg" alt="" width="20%"> |



![](imgs/12-1_Gantt_chart.png)