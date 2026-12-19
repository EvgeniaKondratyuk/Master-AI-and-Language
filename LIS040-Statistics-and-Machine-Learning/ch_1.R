
# Intro to R #
2+2
3 - 2
3 / 2 
3 * 2
2 ^ 2 # 2 squared
2 ^ 3 # two to the power of three

(2 + 3) * 3
2 + (3 * 3)

# Built-in functions
sqrt(4) # square root
abs (-2) # absolute value

# Assign variable
x <- 2 * 3
x
x / 2
ls()

# Numeric vectors

x <- c(2.3, 1, 5)
x
length(x)
mode(x)
class(x)

mynums <- 10:1
mynums
sum(mynums)
min(mynums)
max(mynums)
range(mynums) # min and max together
diff(mynums) # range: difference between min and max
mean(mynums) # arithmetic mean
sd(mynums) # standard deviation
median(mynums) # median
mynums - 5 # subtract 5 from each number
mynums/2 # divide every number by 2

# Indexing

mynums[1]
mynums[2]
mynums[1:4]
mynums[-2] # retrieve everything except second position
1:100

# Logical vectors

mynums > 3 # values greater than 3 (True/False)?
mynums >= 3 # values greater or equal to 3 (True/False)?
mynums < 4 # values smaller than 4 (True/False)?
mynums == 4 # values equal to 4 (True/False)?
mynums != 4 # values not equal to 4 (True/False)?
mylog <- mynums >= 3
mylog
class(mylog)
mynums[mylog]
mynums[mynums >= 3]

# Caracter vectors

gender <- c('F', 'M', 'M', 'F', 'F')
gender
class(gender)
gender[2]
gender[gender == 'F']

# Factor vectors

gender <- as.factor(gender)
gender
levels(gender)
gender[3] <- "not_declared"
gender
levels(gender) <- c('F', 'M', 'not_declared')
gender[3] <- 'not_declared'
gender

# Data Frames

participant <- c('louis', 'paula', 'vincenzo')
mydf <- data.frame(participant, score = c(67, 85, 32))
mydf
nrow(df)
ncol(df)
colnames(mydf)
mydf$score
mydf$participant
mean(mydf$score)
str(mydf) # structure
summary(mydf)
mydf[1,] # retrieve 1st row
mydf[ ,2] # retrieve 2nd column
mydf[1, 2, ] # retrieve 1st entry from 2nd column
mydf[1:2,] # retrieve first two rows
mydf[ ,1][2] # retrieve 1st column, second entry
mydf[mydf$participant == 'vincenzo', ] # extract only those rows for which the statement is 'True'
mydf[mydf$participant == 'vincenzo', ] $score # to index a specific column

# Loading files

getwd()
list.files()
nettle <- read.csv('nettle_1999_climate.csv') # loading the file and assigning it to a variable
head(nettle)
tail(nettle)
mydf <- read.table('example_file.txt', sep = '\t', header = TRUE)
mydf
x <- readLines('example_file.txt', n =2)
x 

# Plotting
hist(nettle$Langs)
hist(nettle$Langs,  col = 'salmon')
head(colors())
hist(nettle$Langs,  col = 'antiquewhite3')

# Installing, Loading, Citing Packages

install.packages('car')
library(car)
citation('car')$textVersion
'car' %in% rownames(installed.packages())
packageVersion('car') 
citation()$textVersion
R.Version()$version.string

# For help

?seq

# Exercises

# Ex.1
plot(x = 1, y = 1, type = 'n',
     xlim = c(-2, 2), ylim = c(-2, 2))
points(x = -1, y = 1)
segments(x0 = -0.5, y0 = -1, x1 = 0.5, y1 = -1)

# Ex.2
install.packages('swirl')
library(swirl)
swirl()

# Ex.4 spot the error
x <- as.numeric(c(2, 3, 4, '4'))
mean(x)
nettle[nettle$Country == 'Yemen', ]
head(nettle)
nettle[2, 5]
nettle[1:4, ]
nettle[1:4, 1:2]
nettle[nettle$Country == 'Bangladesh', ]
nettle[nettle$Country == 'Bangladesh', 5]
nettle[nettle$Country == 'Bangladesh', ] [, 5]
nettle[nettle$Country == 'Bangladesh', ] $Langs
nettle[nettle$Country == 'Bangladesh', 'Langs']
nettle[1:4, ]$Langs[2]
nettle[1:4, c('Country', "Langs")]
head(nettle[,])
